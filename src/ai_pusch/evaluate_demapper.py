"""Evaluate conventional vs. learned LLR generation (demapping).

Every receiver shares the same received slots. Receivers differ in exactly
two places, so each comparison isolates one block:

* channel estimate: LS, CNN-refined LS, or perfect CSI;
* LLR generation after LMMSE equalization: max-log, exact APP, or the MLP
  (trained behind LS, or trained behind the CNN estimator).

Outputs ``metrics.csv`` (BER, BLER + Wilson CI, goodput, BMI),
``bmi_by_symbol.csv`` (LLR quality per OFDM symbol), plots, and metadata.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import sionna
import torch

from .demapper import NeuralDemapper
from .metrics import bit_and_block_errors, wilson_interval, write_csv
from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink

RECEIVERS = (
    # name, estimator, demapper
    ("LS + max-log", "ls", "maxlog"),
    ("LS + APP", "ls", "app"),
    ("LS + neural demapper", "ls", "neural"),
    ("CNN est. + max-log", "cnn", "maxlog"),
    ("CNN est. + neural demapper (LS-trained)", "cnn", "neural"),
    ("CNN est. + neural demapper (CNN-trained)", "cnn", "neural_cnn"),
    ("Perfect CSI + max-log", "perfect", "maxlog"),
)


def _softplus_bce(llr: torch.Tensor, coded: torch.Tensor) -> torch.Tensor:
    signs = 2.0 * coded.to(llr.dtype) - 1.0
    return torch.nn.functional.softplus(-signs * llr)


def _latency_ms(fn, repeats: int = 40) -> tuple[float, float]:
    with torch.inference_mode():
        for _ in range(8):
            fn()
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            timings.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(timings), float(
        torch.tensor(timings).quantile(0.95).item()
    )


def evaluate(
    demapper_checkpoint: str | Path,
    cnn_checkpoint: str | Path,
    demapper_cnn_checkpoint: str | Path,
    ebno_values: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0),
    batches: int = 60,
    batch_size: int = 8,
    output_dir: str | Path = "results/demapper",
    seed: int = 2718,
) -> list[dict[str, object]]:
    torch.manual_seed(seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    link = PUSCHLink(LinkConfig(), device=device)

    dm_ckpt = torch.load(demapper_checkpoint, map_location=device, weights_only=False)
    neural = NeuralDemapper(dm_ckpt["num_bits_per_symbol"]).to(device).eval()
    neural.load_state_dict(dm_ckpt["state_dict"])
    dm_cnn_ckpt = torch.load(
        demapper_cnn_checkpoint, map_location=device, weights_only=False
    )
    neural_cnn = NeuralDemapper(dm_cnn_ckpt["num_bits_per_symbol"]).to(device).eval()
    neural_cnn.load_state_dict(dm_cnn_ckpt["state_dict"])
    cnn_ckpt = torch.load(cnn_checkpoint, map_location=device, weights_only=False)
    refiner = ChannelRefiner().to(device).eval()
    refiner.load_state_dict(cnn_ckpt["state_dict"])

    detectors = {
        "maxlog": link.make_detector("maxlog"),
        "app": link.make_detector("app"),
        "neural": link.make_detector(neural),
        "neural_cnn": link.make_detector(neural_cnn),
    }
    layer_demapper = link.baseline_receiver._layer_demapper
    tb_decoder = link.baseline_receiver._tb_decoder
    distance = detectors["neural"].dmrs_distance
    symbol_ids = torch.unique(distance)
    bits_per_symbol = link.num_bits_per_symbol

    # Latency of LLR generation for one slot (equalizer + demapper).
    _, y1, _, no1, _ = link.sample_batch(1, (8.0, 8.0), (8.0, 18.0))
    h1, e1 = link.ls_estimator(y1, no1)
    latency = {
        name: _latency_ms(lambda d=det: d(y1, h1, e1, no1))
        for name, det in detectors.items()
        if name != "neural_cnn"  # same architecture as "neural"
    }

    rows: list[dict[str, object]] = []
    symbol_rows: list[dict[str, object]] = []
    for ebno in ebno_values:
        stats = {
            name: {"bit_errors": 0, "num_bits": 0, "block_errors": 0, "bce": 0.0}
            for name, _, _ in RECEIVERS
        }
        per_symbol = {
            name: torch.zeros(symbol_ids.numel(), dtype=torch.float64)
            for name in ("LS + max-log", "LS + APP", "LS + neural demapper")
        }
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
                coded = link.coded_bits(bits)
                h_ls, err_var = link.ls_estimator(y, no)
                estimates = {
                    "ls": (h_ls, err_var),
                    "cnn": (refiner(h_ls, err_var), err_var),
                    "perfect": (
                        link.align_true_channel(h_true, h_ls),
                        torch.zeros(1, device=device),
                    ),
                }
                for name, est, dem in RECEIVERS:
                    h_hat, ev = estimates[est]
                    raw_llr = detectors[dem](y, h_hat, ev, no)
                    llr = layer_demapper(raw_llr)
                    bits_hat, _ = tb_decoder(llr)
                    be, nb, blk = bit_and_block_errors(bits_hat, bits)
                    s = stats[name]
                    s["bit_errors"] += be
                    s["num_bits"] += nb
                    s["block_errors"] += blk
                    s["bce"] += float(_softplus_bce(llr, coded).mean().item())
                    if name in per_symbol:
                        # single layer: raw LLRs are [batch, tx, 1, n*bits]
                        bce = _softplus_bce(
                            raw_llr.reshape(*raw_llr.shape[:-1], -1, bits_per_symbol),
                            coded.reshape(*raw_llr.shape[:-1], -1, bits_per_symbol),
                        ).mean(dim=-1)
                        for k, sid in enumerate(symbol_ids):
                            per_symbol[name][k] += float(
                                bce[..., distance == sid].mean().item()
                            )

        total_blocks = batches * batch_size * link.config.num_users
        tbs = int(link.pusch_configs[0].tb_size)
        ln2 = torch.log(torch.tensor(2.0)).item()
        for name, est, dem in RECEIVERS:
            s = stats[name]
            bler = s["block_errors"] / total_blocks
            lo, hi = wilson_interval(s["block_errors"], total_blocks)
            rows.append(
                {
                    "receiver": name,
                    "estimator": est,
                    "demapper": dem,
                    "ebno_db": float(ebno),
                    "ber": s["bit_errors"] / max(s["num_bits"], 1),
                    "bler": bler,
                    "block_errors": s["block_errors"],
                    "blocks": total_blocks,
                    "bler_ci95_low": lo,
                    "bler_ci95_high": hi,
                    "goodput_bits_per_slot_per_user": tbs * (1.0 - bler),
                    "bmi": 1.0 - (s["bce"] / batches) / ln2,
                }
            )
        for name, acc in per_symbol.items():
            for k, sid in enumerate(symbol_ids):
                symbol_rows.append(
                    {
                        "receiver": name,
                        "ebno_db": float(ebno),
                        "dmrs_distance_symbols": int(round(float(sid) * 13)),
                        "bmi": 1.0 - (float(acc[k]) / batches) / ln2,
                    }
                )
        summary = ", ".join(
            f"{n}: {stats[n]['block_errors']}" for n, _, _ in RECEIVERS
        )
        print(f"Eb/N0={ebno:g} dB, block errors / {total_blocks}: {summary}", flush=True)

    out = Path(output_dir)
    write_csv(rows, out / "metrics.csv")
    write_csv(symbol_rows, out / "bmi_by_symbol.csv")
    plot(rows, symbol_rows, out / "figures")
    metadata = {
        "demapper_checkpoint": str(demapper_checkpoint),
        "demapper_cnn_checkpoint": str(demapper_cnn_checkpoint),
        "cnn_checkpoint": str(cnn_checkpoint),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "sionna_version": sionna.__version__,
        "platform": platform.platform(),
        "device": device,
        "evaluation_seed": seed,
        "demapper_training": {
            k: dm_ckpt.get(k)
            for k in ("seed", "steps", "batch_size", "learning_rate", "num_parameters")
        },
        "demapper_cnn_training": {
            k: dm_cnn_ckpt.get(k) for k in ("seed", "steps", "batch_size")
        },
        "cnn_training": {k: cnn_ckpt.get(k) for k in ("seed", "steps", "batch_size")},
        "ebno_values_db": list(ebno_values),
        "blocks_per_curve_point": batches * batch_size * link.config.num_users,
        "training_speed_mps": [
            link.config.min_training_speed_mps,
            link.config.max_training_speed_mps,
        ],
        "test_speed_mps": [
            link.config.min_test_speed_mps,
            link.config.max_test_speed_mps,
        ],
        "llr_generation_latency_ms_per_slot_p50_p95": latency,
        "latency_note": "LMMSE equalization + demapping for one slot, two users; "
        "excludes channel estimation and LDPC decoding.",
    }
    with (out / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(f"Wrote results under {out.resolve()}")
    return rows


def plot(rows, symbol_rows, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for name, _, _ in RECEIVERS:
        sel = sorted(
            (r for r in rows if r["receiver"] == name), key=lambda r: r["ebno_db"]
        )
        x = [r["ebno_db"] for r in sel]
        y = [max(r["bler"], 1e-4) for r in sel]
        lo = [max(r["bler_ci95_low"], 1e-4) for r in sel]
        hi = [r["bler_ci95_high"] for r in sel]
        ax.errorbar(
            x, y,
            yerr=([v - l for v, l in zip(y, lo)], [h - v for v, h in zip(y, hi)]),
            marker="o", capsize=3, label=name,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("BLER")
    ax.set_title("PUSCH BLER, held-out 8–18 m/s (95% Wilson intervals)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bler_demapper.png", dpi=180)
    plt.close(fig)

    ebnos = sorted({r["ebno_db"] for r in symbol_rows})
    pick = ebnos[len(ebnos) // 2]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for name in ("LS + max-log", "LS + APP", "LS + neural demapper"):
        sel = sorted(
            (r for r in symbol_rows if r["receiver"] == name and r["ebno_db"] == pick),
            key=lambda r: r["dmrs_distance_symbols"],
        )
        ax.plot(
            [r["dmrs_distance_symbols"] for r in sel],
            [r["bmi"] for r in sel],
            marker="o", label=name,
        )
    ax.set_xlabel("OFDM symbols from the DMRS")
    ax.set_ylabel("Bitwise mutual information")
    ax.set_title(f"LLR quality vs. distance from pilot, Eb/N0 = {pick:g} dB")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "bmi_vs_dmrs_distance.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demapper-checkpoint", default="artifacts/neural_demapper.pt")
    parser.add_argument("--cnn-checkpoint", default="artifacts/channel_refiner.pt")
    parser.add_argument(
        "--demapper-cnn-checkpoint", default="artifacts/neural_demapper_cnn.pt"
    )
    parser.add_argument("--ebno", nargs="+", type=float, default=[0, 4, 8, 12, 16])
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default="results/demapper")
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args()
    evaluate(
        args.demapper_checkpoint,
        args.cnn_checkpoint,
        args.demapper_cnn_checkpoint,
        tuple(args.ebno),
        args.batches,
        args.batch_size,
        args.output_dir,
        args.seed,
    )


if __name__ == "__main__":
    main()
