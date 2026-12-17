"""Learned soft demapper (LLR generation) after LMMSE equalization.

The conventional PUSCH receiver computes bit LLRs from the LMMSE-equalized
symbol ``x_hat`` and its effective noise variance ``no_eff`` with a max-log
(or exact APP) demapper. Both assume that the post-equalization error is
circularly-symmetric Gaussian with variance ``no_eff``. That assumption breaks
when the channel estimate is stale: with one front-loaded DMRS symbol, OFDM
symbols far from the pilot see channel ageing that ``no_eff`` does not
include, so their LLRs are over-confident.

``NeuralDemapper`` is a small per-resource-element MLP that maps
``(Re x_hat, Im x_hat, log10 no_eff, distance-to-DMRS)`` to one LLR per bit.
It is trained with binary cross-entropy against the transmitted coded bits,
which is the bit-metric-decoding objective. The equalizer, layer demapper and
LDPC decoder stay unchanged, so any BLER change comes from the LLRs alone.
"""

from __future__ import annotations

import torch
from torch import nn

from sionna.phy.mapping import Demapper
from sionna.phy.ofdm import LMMSEEqualizer


def data_symbol_dmrs_distance(resource_grid) -> torch.Tensor:
    """Normalized OFDM-symbol distance from each data RE to the nearest DMRS.

    Sionna orders data resource elements row-major over the
    ``[ofdm_symbol, effective_subcarrier]`` pilot mask, so the returned vector
    lines up with the last axis of the equalizer output.
    """
    mask = resource_grid.pilot_pattern.mask[0, 0].to(torch.bool)
    num_symbols = mask.shape[0]
    pilot_symbols = torch.nonzero(mask.any(dim=1)).flatten()
    if pilot_symbols.numel() == 0:
        raise ValueError("resource grid has no pilot symbols")
    symbol_index = torch.arange(num_symbols)
    distance = (symbol_index[:, None] - pilot_symbols[None, :]).abs().min(dim=1).values
    per_re = distance[:, None].expand_as(mask)[~mask]
    return per_re.to(torch.float32) / float(num_symbols - 1)


class NeuralDemapper(nn.Module):
    """Per-RE MLP that outputs bit LLRs, ``log(P(b=1)/P(b=0))``."""

    num_features = 4

    def __init__(self, num_bits_per_symbol: int, width: int = 64) -> None:
        super().__init__()
        self.num_bits_per_symbol = int(num_bits_per_symbol)
        self.layers = nn.Sequential(
            nn.Linear(self.num_features, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, self.num_bits_per_symbol),
        )

    @staticmethod
    def features(
        x_hat: torch.Tensor,
        no_eff: torch.Tensor,
        dmrs_distance: torch.Tensor,
    ) -> torch.Tensor:
        """Stack real-valued features: ``[..., num_data_symbols, 4]``."""
        no_eff = no_eff.expand_as(x_hat.real).clamp_min(1e-10)
        # Scale x_hat by 1/sqrt(no_eff) as well, so the MLP sees the same SNR
        # scaling a textbook demapper uses, which speeds up training.
        scale = torch.rsqrt(no_eff)
        return torch.stack(
            (
                x_hat.real * scale,
                x_hat.imag * scale,
                torch.log10(no_eff),
                dmrs_distance.to(x_hat.real.dtype).expand_as(x_hat.real),
            ),
            dim=-1,
        )

    def forward(
        self,
        x_hat: torch.Tensor,
        no_eff: torch.Tensor,
        dmrs_distance: torch.Tensor,
    ) -> torch.Tensor:
        llr = self.layers(self.features(x_hat, no_eff, dmrs_distance))
        # [..., n, bits] -> [..., n * bits], the layout Sionna's demapper uses.
        return llr.flatten(start_dim=-2)


class EqualizerDemapperDetector(nn.Module):
    """LMMSE equalizer followed by a chosen demapper.

    A drop-in ``mimo_detector`` for ``sionna.phy.nr.PUSCHReceiver``. With
    ``demapper="maxlog"`` it reproduces Sionna's default LinearDetector
    exactly; ``"app"`` gives the exact Gaussian LLRs; passing a
    ``NeuralDemapper`` gives the learned LLRs.
    """

    def __init__(
        self,
        resource_grid,
        stream_management,
        num_bits_per_symbol: int,
        demapper: str | NeuralDemapper = "maxlog",
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.equalizer = LMMSEEqualizer(
            resource_grid, stream_management, device=device
        )
        self.register_buffer(
            "dmrs_distance",
            data_symbol_dmrs_distance(resource_grid).to(device),
            persistent=False,
        )
        if isinstance(demapper, str):
            self.classical = Demapper(
                demapper, "qam", int(num_bits_per_symbol), device=device
            )
            self.neural = None
        else:
            self.classical = None
            self.neural = demapper

    def equalize(self, y, h_hat, err_var, no):
        return self.equalizer(y, h_hat, err_var, no)

    def forward(self, y, h_hat, err_var, no):
        x_hat, no_eff = self.equalize(y, h_hat, err_var, no)
        if self.neural is not None:
            return self.neural(x_hat, no_eff, self.dmrs_distance)
        return self.classical(x_hat, no_eff)
