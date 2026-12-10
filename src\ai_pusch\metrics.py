"""Metrics and plotting helpers for link-level experiments."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import torch


def channel_nmse(h_est: torch.Tensor, h_true: torch.Tensor) -> torch.Tensor:
    """Return normalized mean-square channel-estimation error."""
    error_power = (h_est - h_true).abs().square().mean()
    channel_power = h_true.abs().square().mean().clamp_min(1e-12)
    return error_power / channel_power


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
        ax.semilogy(x, y, marker="o", label=method)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("BLER")
    ax.set_title("PUSCH block error rate")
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
