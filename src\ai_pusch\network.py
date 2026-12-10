"""Small residual CNN for refining pilot-based channel estimates."""

from __future__ import annotations

import torch
from torch import nn


class ResidualUnit(nn.Module):
    """Two-convolution residual unit for time-frequency channel grids."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.layers(inputs))


class ChannelRefiner(nn.Module):
    """Predict a residual correction to a complex LS channel estimate.

    Expected channel-estimate shape:
    ``[batch, rx, rx_ant, tx, stream, ofdm_symbol, subcarrier]``.
    The first five axes are flattened into independent channel maps. The CNN
    sees real(H_LS), imag(H_LS), and log(error variance) and predicts a complex
    correction for every OFDM symbol and effective subcarrier.
    """

    def __init__(self, width: int = 32, depth: int = 3) -> None:
        super().__init__()
        if width < 4:
            raise ValueError("width must be at least 4")
        if depth < 1:
            raise ValueError("depth must be positive")

        self.input_layer = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.residual_units = nn.Sequential(
            *(ResidualUnit(width) for _ in range(depth))
        )
        self.output_layer = nn.Conv2d(width, 2, kernel_size=3, padding=1)

        # Start from the conventional LS estimate; training learns only the
        # correction that the data supports.
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(
        self,
        h_ls: torch.Tensor,
        err_var: torch.Tensor,
    ) -> torch.Tensor:
        if h_ls.ndim != 7 or not torch.is_complex(h_ls):
            raise ValueError("h_ls must be a rank-7 complex Sionna channel tensor")
        if not torch.is_floating_point(err_var):
            raise ValueError("err_var must be a real-valued tensor")

        original_shape = h_ls.shape
        h_maps = h_ls.reshape(-1, *original_shape[-2:])
        err_maps = err_var.expand_as(h_ls).reshape(-1, *original_shape[-2:])
        features = torch.stack(
            (
                h_maps.real,
                h_maps.imag,
                torch.log10(err_maps.clamp_min(1e-8)),
            ),
            dim=1,
        )

        hidden = self.input_layer(features)
        hidden = self.residual_units(hidden)
        correction = self.output_layer(hidden)
        h_refined = torch.complex(
            h_maps.real + correction[:, 0],
            h_maps.imag + correction[:, 1],
        )
        return h_refined.reshape(original_shape)


class LearnedPUSCHEstimator(nn.Module):
    """Drop-in callable estimator for ``PUSCHReceiver``."""

    def __init__(self, ls_estimator: nn.Module, refiner: ChannelRefiner) -> None:
        super().__init__()
        self.ls_estimator = ls_estimator
        self.refiner = refiner

    def forward(
        self,
        y: torch.Tensor,
        no: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_ls, err_var = self.ls_estimator(y, no)
        return self.refiner(h_ls, err_var), err_var
