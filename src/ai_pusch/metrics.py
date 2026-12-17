"""Metrics and plotting helpers for link-level experiments."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import torch


def channel_nmse(h_est: torch.Tensor, h_true: torch.Tensor) -> torch.Tensor:
    """Return normalized mean-square channel-estimation error."""
    error_power = (h_est - h_true).abs().square().mean()
    channel_power = h_true.abs().square().mean().clamp_min(1e-12)
    return error_power / channel_power


def bitwise_mutual_information(llr: torch.Tensor, coded_bits: torch.Tensor) -> float:
    """Estimate of achievable bits per coded bit from LLRs (higher is better).

    ``BMI = 1 - E[log2(1 + exp(-(2b - 1) * LLR))]``. It measures LLR quality
    directly: it penalizes both wrong signs and over- or under-confidence,
    and equals ``1 - BCE / ln 2`` for the BCE loss used to train the demapper.
    """
    signs = 2.0 * coded_bits.to(llr.dtype) - 1.0
    bce = torch.nn.functional.softplus(-signs * llr).mean()
    return float(1.0 - bce.item() / math.log(2.0))


def bit_and_block_errors(
    bits_hat: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[int, int, int]:
    """Return bit errors, number of bits, and transport-block errors."""
    errors = bits_hat.to(torch.bool) != bits.to(torch.bool)
    bit_errors = int(errors.sum().item())
    num_bits = int(errors.numel())
    block_errors = int(errors.any(dim=-1).sum().item())
    return bit_errors, num_bits, block_errors


def wilson_interval(
    errors: int,
    trials: int,
    z_score: float = 1.96,
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    if errors < 0 or errors > trials:
        raise ValueError("errors must be between zero and trials")
    if z_score <= 0:
        raise ValueError("z_score must be positive")

    proportion = errors / trials
    z_squared = z_score**2
    denominator = 1.0 + z_squared / trials
    center = (proportion + z_squared / (2.0 * trials)) / denominator
    margin = z_score * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z_squared / (4.0 * trials**2)
    ) / denominator
    return max(center - margin, 0.0), min(center + margin, 1.0)


def write_csv(rows: Iterable[dict[str, object]], path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write an empty result table")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows: list[dict[str, object]], output_dir: str | Path) -> None:
    """Write BLER and NMSE curves from rows returned by evaluation."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    methods = sorted({str(row["receiver"]) for row in rows})

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        selected = [row for row in rows if row["receiver"] == method]
        selected.sort(key=lambda row: float(row["ebno_db"]))
        x = [float(row["ebno_db"]) for row in selected]
        y = [max(float(row["bler"]), 1e-5) for row in selected]
        lower = [
            max(float(row["bler_ci95_low"]), 1e-5) for row in selected
        ]
        upper = [float(row["bler_ci95_high"]) for row in selected]
        yerr = (
            [max(value - low, 0.0) for value, low in zip(y, lower)],
            [max(high - value, 0.0) for value, high in zip(y, upper)],
        )
        ax.errorbar(x, y, yerr=yerr, marker="o", capsize=3, label=method)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("BLER")
    ax.set_title("PUSCH block error rate (95% Wilson intervals)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "bler_vs_ebno.png", dpi=180)
    plt.close(fig)

    estimator_rows = [row for row in rows if row.get("nmse") is not None]
    if estimator_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for method in sorted({str(row["receiver"]) for row in estimator_rows}):
            selected = [row for row in estimator_rows if row["receiver"] == method]
            selected.sort(key=lambda row: float(row["ebno_db"]))
            x = [float(row["ebno_db"]) for row in selected]
            y = [max(float(row["nmse"]), 1e-8) for row in selected]
            ax.semilogy(x, y, marker="o", label=method)
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel("Channel NMSE")
        ax.set_title("Channel-estimation error")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "nmse_vs_ebno.png", dpi=180)
        plt.close(fig)

