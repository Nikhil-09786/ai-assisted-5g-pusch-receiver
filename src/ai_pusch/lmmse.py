"""Conventional LMMSE channel estimation baseline.

The LS estimator gives noisy estimates on the DMRS resource elements, and
linear interpolation fills the rest of the grid. Sionna's
``PUSCHLMMSEChannelEstimator`` instead uses the channel's second-order
statistics: how strongly the channel is correlated across subcarriers (set by
the delay spread) and across OFDM symbols (set by the Doppler spread). It
computes the linear minimum-mean-square-error estimate on the whole grid,
with CDM/OCC despreading for users that share DMRS resource elements.

The covariances are measured from **training-speed** channels (0-8 m/s),
which are the same conditions the CNN is trained on. So neither the
conventional nor the learned estimator sees the test conditions.
"""

from __future__ import annotations

from pathlib import Path

import torch
from sionna.phy.nr import PUSCHLMMSEChannelEstimator


def estimate_covariances(
    link, num_batches: int = 40, batch_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Empirical time and frequency covariances from training-speed channels.

    Returns ``(R_time [S, S], R_freq [F, F])`` complex, each with mean
    diagonal 1, matching the normalized channel's unit average power.
    """
    r_t = 0
    r_f = 0
    speeds = (link.config.min_training_speed_mps, link.config.max_training_speed_mps)
    with torch.no_grad():
        for _ in range(num_batches):
            _, y, h_true, no, _ = link.sample_batch(batch_size, (10.0, 10.0), speeds)
            h_ls, _ = link.ls_estimator(y, no)
            h = link.align_true_channel(h_true, h_ls)  # [..., S, F]
            h = h.reshape(-1, *h.shape[-2:])
            r_f = r_f + torch.einsum("nsf,nsg->fg", h, h.conj()) / (h.shape[0] * h.shape[1])
            r_t = r_t + torch.einsum("nsf,ntf->st", h, h.conj()) / (h.shape[0] * h.shape[2])
    r_t = r_t / num_batches
    r_f = r_f / num_batches
    return r_t / r_t.diagonal().real.mean(), r_f / r_f.diagonal().real.mean()


def load_or_estimate_covariances(
    link, path: str | Path = "artifacts/covariances.pt", seed: int = 77
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache the covariances so every script uses exactly the same ones."""
    path = Path(path)
    tag = (link.pusch_configs[0].dmrs.additional_position, link.config.num_prbs)
    if path.exists():
        saved = torch.load(path, weights_only=False)
        if saved.get("tag") == tag:
            return saved["r_time"], saved["r_freq"]
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    r_t, r_f = estimate_covariances(link)
    torch.set_rng_state(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"r_time": r_t, "r_freq": r_f, "tag": tag, "seed": seed}, path)
    return r_t, r_f


def make_lmmse_estimator(link, r_time, r_freq) -> PUSCHLMMSEChannelEstimator:
    c = link.pusch_configs[0]
    return PUSCHLMMSEChannelEstimator(
        link.transmitter.resource_grid,
        c.dmrs.length,
        c.dmrs.additional_position,
        c.dmrs.num_cdm_groups_without_data,
        cov_mat_time=r_time.to(link.device),
        cov_mat_freq=r_freq.to(link.device),
        order="f-t",
        device=link.device,
    )
