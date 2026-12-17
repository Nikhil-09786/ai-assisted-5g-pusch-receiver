"""Evaluate LS, CNN-refined, and perfect-CSI PUSCH receivers."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import sionna

from .metrics import (
    bit_and_block_errors,
    channel_nmse,
    plot_curves,
    wilson_interval,
    write_csv,
)
from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _predict(receiver, y, no, h_true=None):
    if h_true is None:
        return receiver(y, no)
    return receiver(y, no, h_true)


def measure_estimator_latency(
    link: PUSCHLink,
    refiner: ChannelRefiner,
    repeats: int = 40,
) -> tuple[float, float]:
    """Measure one-slot estimator latency after warm-up on the active device."""
    _, y, _, no, _ = link.sample_batch(
        1,
        ebno_range_db=(8.0, 8.0),
        speed_range_mps=(
            link.config.min_test_speed_mps,
            link.config.max_test_speed_mps,
        ),
    )
    timings_ms: list[float] = []
    refiner.eval()
    with torch.inference_mode():
        for _ in range(8):
            h_ls, err_var = link.ls_estimator(y, no)
            _ = refiner(h_ls, err_var)
        _sync(link.device)
        for _ in range(repeats):
            _sync(link.device)
            start = time.perf_counter()
            h_ls, err_var = link.ls_estimator(y, no)
            _ = refiner(h_ls, err_var)
            _sync(link.device)
            timings_ms.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(timings_ms), float(
        torch.tensor(timings_ms, dtype=torch.float32).quantile(0.95).item()
    )


def evaluate(
    checkpoint: str | Path,
    ebno_values: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0),
    batches: int = 60,
    batch_size: int = 8,
    output_dir: str | Path = "results",
    seed: int = 2718,
) -> list[dict[str, object]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    link = PUSCHLink(LinkConfig(), device=device)
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    refiner = ChannelRefiner().to(device)
    refiner.load_state_dict(checkpoint_data["state_dict"])
    refiner.eval()

    learned_receiver = link.make_learned_receiver(refiner)
    receivers = {
        "LS + LMMSE": (link.baseline_receiver, False),
        "CNN-refined LS + LMMSE": (learned_receiver, False),
        "Perfect CSI + LMMSE": (link.perfect_csi_receiver, True),
    }
    latency_p50, latency_p95 = measure_estimator_latency(link, refiner)
    rows: list[dict[str, object]] = []

    for ebno in ebno_values:
        counters = {
            name: {"bit_errors": 0, "num_bits": 0, "block_errors": 0}
            for name in receivers
        }
        nmse_sums = {"LS + LMMSE": 0.0, "CNN-refined LS + LMMSE": 0.0}
        nmse_count = 0

        for _ in range(batches):
            bits, y, h_true, no, _ = link.sample_batch(
                batch_size,
                ebno_range_db=(ebno, ebno),
                speed_range_mps=(
                    link.config.min_test_speed_mps,
                    link.config.max_test_speed_mps,
                ),
            )
            with torch.inference_mode():
                h_ls, err_var = link.ls_estimator(y, no)
                h_target = link.align_true_channel(h_true, h_ls)
                h_refined = refiner(h_ls, err_var)
                nmse_sums["LS + LMMSE"] += float(channel_nmse(h_ls, h_target).item())
                nmse_sums["CNN-refined LS + LMMSE"] += float(
                    channel_nmse(h_refined, h_target).item()
                )
            nmse_count += 1

            with torch.inference_mode():
                for name, (receiver, needs_perfect_csi) in receivers.items():
                    if needs_perfect_csi:
                        bits_hat, _ = _predict(receiver, y, no, h_true)
                    else:
                        bits_hat, _ = _predict(receiver, y, no)
                    bit_errors, num_bits, block_errors = bit_and_block_errors(
                        bits_hat, bits
                    )
                    counters[name]["bit_errors"] += bit_errors
                    counters[name]["num_bits"] += num_bits
                    counters[name]["block_errors"] += block_errors

        total_blocks = batches * batch_size * link.config.num_users
        transport_block_size = int(link.pusch_configs[0].tb_size)
        for name in receivers:
            stats = counters[name]
            ber = stats["bit_errors"] / max(stats["num_bits"], 1)
            bler = stats["block_errors"] / max(total_blocks, 1)
            bler_ci95_low, bler_ci95_high = wilson_interval(
                stats["block_errors"], total_blocks
            )
            nmse = nmse_sums[name] / nmse_count if name in nmse_sums else None
            rows.append(
                {
                    "receiver": name,
                    "ebno_db": float(ebno),
                    "ber": ber,
                    "bler": bler,
                    "block_errors": stats["block_errors"],
                    "bler_ci95_low": bler_ci95_low,
                    "bler_ci95_high": bler_ci95_high,
                    "goodput_bits_per_slot_per_user": transport_block_size
                    * (1.0 - bler),
                    "nmse": nmse,
                    "cnn_estimator_p50_ms_per_slot": latency_p50
                    if name == "CNN-refined LS + LMMSE"
                    else None,
                    "cnn_estimator_p95_ms_per_slot": latency_p95
                    if name == "CNN-refined LS + LMMSE"
                    else None,
                    "test_speed_min_mps": link.config.min_test_speed_mps,
                    "test_speed_max_mps": link.config.max_test_speed_mps,
                    "device": device,
                    "blocks_per_curve_point": total_blocks,
                }
            )
        print(f"Finished Eb/N0={ebno:g} dB ({total_blocks} blocks per receiver)")

    output_path = Path(output_dir)
    write_csv(rows, output_path / "metrics.csv")
    plot_curves(rows, output_path / "figures")
    metadata = {
        "checkpoint": str(checkpoint),
        "source_revision": os.environ.get("GITHUB_SHA"),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "sionna_version": sionna.__version__,
        "platform": platform.platform(),
        "seed": seed,
        "device": device,
        "training_seed": checkpoint_data.get("seed"),
        "training_steps": checkpoint_data.get("steps"),
        "training_batch_size": checkpoint_data.get("batch_size"),
        "training_device": checkpoint_data.get("device_used_for_training"),
        "ebno_values_db": list(ebno_values),
        "batches_per_point": batches,
        "batch_size": batch_size,
        "blocks_per_curve_point": batches * batch_size * link.config.num_users,
        "training_speed_mps": [
            link.config.min_training_speed_mps,
            link.config.max_training_speed_mps,
        ],
        "test_speed_mps": [
            link.config.min_test_speed_mps,
            link.config.max_test_speed_mps,
        ],
        "cnn_estimator_latency_p50_ms_per_slot": latency_p50,
        "cnn_estimator_latency_p95_ms_per_slot": latency_p95,
    }
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(f"Wrote metrics and plots under {output_path.resolve()}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/channel_refiner.pt")
    parser.add_argument("--ebno", nargs="+", type=float, default=[0, 4, 8, 12, 16])
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args()
    evaluate(
        checkpoint=args.checkpoint,
        ebno_values=tuple(args.ebno),
        batches=args.batches,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

