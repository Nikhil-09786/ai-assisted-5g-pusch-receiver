"""Unified evaluation of every receiver on shared received slots.

Three studies, all on the held-out test speeds unless stated:

``bler``    BLER, goodput and channel NMSE vs. Eb/N0 for each receiver.
            Receivers process the *same* slots, so differences are tested
            with McNemar's paired test against the strongest conventional
            receiver (LMMSE estimation).
``speed``   BLER vs. UE speed (0-30 m/s) at a fixed SNR.
``dmrs``    Pilot overhead: the 1-DMRS receivers against conventional
            receivers that get a second DMRS symbol (more pilots, fewer data
            resource elements, smaller transport block). Compared at equal
            per-RE SNR on throughput (Mbit/s per user).

Outputs go to ``results/v2/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sionna
import torch

from .demapper import NeuralDemapper
from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink

SLOT_S = 0.5e-3  # 30 kHz subcarrier spacing
REFERENCE = "LMMSE est."  # strongest conventional receiver


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired block-error outcomes."""
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def _load_cnn(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ChannelRefiner().to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m, ck.get("base_estimator", "ls")


def _load_demapper(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = NeuralDemapper(ck["num_bits_per_symbol"]).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m


class ReceiverBank:
    """Runs several receiver variants on the same received slot."""

    def __init__(self, link: PUSCHLink, spec: dict):
        self.link = link
        self.spec = spec  # name -> (base, cnn or None, demapper)
        self.detectors = {}
        for name, (_, _, dem) in spec.items():
            key = id(dem) if not isinstance(dem, str) else dem
            if key not in self.detectors:
                self.detectors[key] = link.make_detector(dem)
        self.layer_demapper = link.baseline_receiver._layer_demapper
        self.tb_decoder = link.baseline_receiver._tb_decoder

    def run(self, bits, y, h_true, no):
        out = {}
        with torch.inference_mode():
            h_ls, e_ls = self.link.ls_estimator(y, no)
            h_t = self.link.align_true_channel(h_true, h_ls)
            bases = {"ls": (h_ls, e_ls), "perfect": (h_t, torch.zeros(1, device=y.device))}
            if any(b == "lmmse" for b, _, _ in self.spec.values()):
                bases["lmmse"] = self.link.lmmse_estimator()(y, no)
            for name, (base, cnn, dem) in self.spec.items():
                h, e = bases[base]
                if cnn is not None:
                    h = cnn(h, e)
                key = id(dem) if not isinstance(dem, str) else dem
                llr = self.layer_demapper(self.detectors[key](y, h, e, no))
                bits_hat, _ = self.tb_decoder(llr)
                err = (bits_hat != bits).any(dim=-1).flatten().cpu().numpy()
                nmse = ((h - h_t).abs().pow(2).sum() / h_t.abs().pow(2).sum()).item()
                out[name] = (err, nmse)
        return out


def build_spec(art: Path, device: str) -> dict:
    spec = {
        "LS est. (linear interp.)": ("ls", None, "maxlog"),
        REFERENCE: ("lmmse", None, "maxlog"),
    }
    for path, label in (
        (art / "cnn_ls_s2026.pt", "CNN on LS"),
        (art / "cnn_lmmse_s2026.pt", "CNN on LMMSE"),
    ):
        if path.exists():
            cnn, base = _load_cnn(path, device)
            spec[label] = (base, cnn, "maxlog")
    dm = art / "demapper_v2.pt"
    if dm.exists():
        ck = torch.load(dm, map_location=device, weights_only=False)
        demapper = _load_demapper(dm, device)
        base = ck.get("base_estimator", "ls")
        cnn = None
        if ck.get("cnn_checkpoint"):
            cnn, base = _load_cnn(ck["cnn_checkpoint"], device)
        label = {"ls": "LS", "lmmse": "LMMSE"}[base] + (" + CNN" if cnn is not None else "")
        spec[f"{label} + neural demapper"] = (base, cnn, demapper)
    spec["Perfect CSI"] = ("perfect", None, "maxlog")
    return spec


def _write(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def study_bler(link, bank, ebnos, batches, batch_size, out: Path):
    rows = []
    tbs = int(link.pusch_configs[0].tb_size)
    speeds = (link.config.min_test_speed_mps, link.config.max_test_speed_mps)
    for ebno in ebnos:
        errs = {n: [] for n in bank.spec}
        nmse = {n: [] for n in bank.spec}
        for _ in range(batches):
            bits, y, h, no, _ = link.sample_batch(batch_size, (ebno, ebno), speeds)
            for n, (e, m) in bank.run(bits, y, h, no).items():
                errs[n].append(e)
                nmse[n].append(m)
        for n in bank.spec:
            e = np.concatenate(errs[n])
            k, total = int(e.sum()), e.size
            lo, hi = wilson(k, total)
            rows.append({
                "receiver": n, "ebno_db": ebno, "block_errors": k, "blocks": total,
                "bler": k / total, "bler_ci95_low": lo, "bler_ci95_high": hi,
                "goodput_mbps_per_user": tbs * (1 - k / total) / SLOT_S / 1e6,
                "channel_nmse_db": 10 * math.log10(max(float(np.mean(nmse[n])), 1e-12)),
                "mcnemar_p_vs_lmmse": mcnemar_p(e, np.concatenate(errs[REFERENCE])),
            })
        print(f"Eb/N0 {ebno:g} dB: " + ", ".join(
            f"{n}={int(np.concatenate(errs[n]).sum())}" for n in bank.spec), flush=True)
    _write(rows, out / "bler.csv")
    return rows


def study_speed(link, bank, ebno, bins, batches, batch_size, out: Path):
    rows = []
    for lo_v, hi_v in bins:
        errs = {n: [] for n in bank.spec}
        for _ in range(batches):
            bits, y, h, no, _ = link.sample_batch(batch_size, (ebno, ebno), (lo_v, hi_v))
            for n, (e, _) in bank.run(bits, y, h, no).items():
                errs[n].append(e)
        for n in bank.spec:
            e = np.concatenate(errs[n])
            lo, hi = wilson(int(e.sum()), e.size)
            rows.append({"receiver": n, "speed_min_mps": lo_v, "speed_max_mps": hi_v,
                         "ebno_db": ebno, "block_errors": int(e.sum()), "blocks": e.size,
                         "bler": e.mean(), "bler_ci95_low": lo, "bler_ci95_high": hi,
                         "mcnemar_p_vs_lmmse": mcnemar_p(e, np.concatenate(errs[REFERENCE]))})
        print(f"speed {lo_v}-{hi_v} m/s done", flush=True)
    _write(rows, out / "speed.csv")
    return rows


def _sample_at_snr(link, batch_size, snr_db, speeds):
    """Like ``sample_batch`` but with per-RE SNR instead of Eb/N0, so links
    with different pilot overhead see the same physical noise level."""
    link.set_topology(batch_size, *speeds)
    no = torch.full((batch_size,), 10 ** (-snr_db / 10), device=link.device)
    x, bits = link.transmitter(batch_size)
    y, h = link.channel(x, no)
    return bits, y, h, no


def study_dmrs(art, device, snrs, batches, batch_size, out: Path, bank1: ReceiverBank):
    link2 = PUSCHLink(replace(LinkConfig(), dmrs_additional_position=1), device=device)
    bank2 = ReceiverBank(link2, {
        "2 DMRS: LS est.": ("ls", None, "maxlog"),
        "2 DMRS: LMMSE est.": ("lmmse", None, "maxlog"),
    })
    rows = []
    speeds = (LinkConfig().min_test_speed_mps, LinkConfig().max_test_speed_mps)
    for link, bank, tag in ((bank1.link, bank1, "1 DMRS: "), (link2, bank2, "")):
        tbs = int(link.pusch_configs[0].tb_size)
        for snr in snrs:
            errs = {n: [] for n in bank.spec}
            for _ in range(batches):
                bits, y, h, no = _sample_at_snr(link, batch_size, snr, speeds)
                for n, (e, _) in bank.run(bits, y, h, no).items():
                    errs[n].append(e)
            for n in bank.spec:
                if n == "Perfect CSI":
                    continue
                e = np.concatenate(errs[n])
                k = int(e.sum())
                lo, hi = wilson(k, e.size)
                rows.append({"receiver": tag + n, "snr_db": snr, "tbs_bits": tbs,
                             "block_errors": k, "blocks": e.size, "bler": k / e.size,
                             "bler_ci95_low": lo, "bler_ci95_high": hi,
                             "throughput_mbps_per_user": tbs * (1 - k / e.size) / SLOT_S / 1e6,
                             "throughput_ci95_low": tbs * (1 - hi) / SLOT_S / 1e6,
                             "throughput_ci95_high": tbs * (1 - lo) / SLOT_S / 1e6})
            print(f"dmrs study {tag or '2 DMRS'} SNR {snr} dB done", flush=True)
    _write(rows, out / "dmrs_overhead.csv")
    return rows


def study_latency(link, bank, out: Path, repeats: int = 30) -> dict:
    """Channel-estimation latency for one slot (2 users), CPU, batch 1.

    Times only the estimation stage of each receiver (LS, LMMSE, CNN on top),
    not detection or decoding, which are identical across receivers.
    """
    import statistics
    import time

    _, y, _, no, _ = link.sample_batch(1, (4.0, 4.0), (8.0, 18.0))
    stages = {"LS est.": lambda: link.ls_estimator(y, no),
              "LMMSE est.": lambda: link.lmmse_estimator()(y, no)}
    for name, (base, cnn, _) in bank.spec.items():
        if cnn is not None:
            est = link.base_estimator(base)
            stages[name] = lambda est=est, cnn=cnn: cnn(*est(y, no))
    result = {}
    with torch.inference_mode():
        for name, fn in stages.items():
            for _ in range(5):
                fn()
            t = []
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                t.append((time.perf_counter() - start) * 1e3)
            result[name] = {"p50_ms": statistics.median(t),
                            "p95_ms": float(np.percentile(t, 95))}
    cnn_params = sum(p.numel() for p in ChannelRefiner().parameters())
    result["cnn_parameters"] = cnn_params
    result["note"] = "CPU, 2 threads, batch 1 (one slot, 2 users), PyTorch eager; estimation stage only"
    (out / "latency.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def required_ebno_db(xs, bler, target=0.1):
    """Eb/N0 where BLER first crosses ``target`` (log-BLER interpolation)."""
    for (x0, b0), (x1, b1) in zip(zip(xs, bler), zip(xs[1:], bler[1:])):
        if b0 >= target >= b1 and b0 > b1:
            l0, l1, lt = (math.log10(max(b, 1e-6)) for b in (b0, b1, target))
            return x0 + (x1 - x0) * (l0 - lt) / (l0 - l1)
    return float("nan")


def summarize(out: Path) -> None:
    rows = list(csv.DictReader((out / "bler.csv").open()))
    summary = []
    for n in dict.fromkeys(r["receiver"] for r in rows):
        sel = [r for r in rows if r["receiver"] == n]
        xs = [float(r["ebno_db"]) for r in sel]
        summary.append({
            "receiver": n,
            "ebno_for_10pct_bler_db": required_ebno_db(xs, [float(r["bler"]) for r in sel]),
            "total_block_errors": sum(int(r["block_errors"]) for r in sel),
            "total_blocks": sum(int(r["blocks"]) for r in sel),
        })
    _write(summary, out / "summary.csv")


def plot(out: Path):
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def read(name):
        p = out / name
        return list(csv.DictReader(p.open())) if p.exists() else []

    def style(n):
        if "Perfect" in n:
            return dict(color="k", ls="-", marker="*")
        if n.startswith("LS est."):
            return dict(color="tab:gray", ls=":", marker="s")
        if n == REFERENCE:
            return dict(color="tab:blue", ls="--", marker="o")
        if "demapper" in n:
            return dict(color="tab:purple", ls="-", marker="D")
        if "CNN on LMMSE" in n:
            return dict(color="tab:red", ls="-", marker="^")
        return dict(color="tab:orange", ls="-", marker="v")

    rows = read("bler.csv")
    if rows:
        fig, ax = plt.subplots(figsize=(7.8, 5))
        for n in dict.fromkeys(r["receiver"] for r in rows):
            sel = [r for r in rows if r["receiver"] == n]
            x = [float(r["ebno_db"]) for r in sel]
            y = [max(float(r["bler"]), 3e-4) for r in sel]
            ax.plot(x, y, label=n + (" (0 errors drawn at floor)" if "Perfect" in n else ""), **style(n))
        ax.set_yscale("log"); ax.set_ylim(3e-4, 1.1)
        ax.set_xlabel("Eb/N0 (dB)"); ax.set_ylabel("BLER")
        ax.set_title(f"PUSCH BLER, held-out 8-18 m/s, {rows[0]['blocks']} blocks per point")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fig_dir / "bler_all.png", dpi=170); plt.close(fig)

    rows = read("speed.csv")
    if rows:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        for n in dict.fromkeys(r["receiver"] for r in rows):
            sel = [r for r in rows if r["receiver"] == n]
            x = [(float(r["speed_min_mps"]) + float(r["speed_max_mps"])) / 2 for r in sel]
            ax.plot(x, [max(float(r["bler"]), 3e-4) for r in sel],
                    label=n + (" (0 errors drawn at floor)" if "Perfect" in n else ""), **style(n))
        ax.axvspan(0, 8, color="0.92", zorder=0, label="training speeds")
        ax.set_yscale("log"); ax.set_xlabel("UE speed (m/s, bin centre)"); ax.set_ylabel("BLER")
        ax.set_title(f"BLER vs. speed at Eb/N0 = {rows[0]['ebno_db']} dB")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fig_dir / "bler_vs_speed.png", dpi=170); plt.close(fig)

    rows = read("dmrs_overhead.csv")
    if rows:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        for n in dict.fromkeys(r["receiver"] for r in rows):
            sel = [r for r in rows if r["receiver"] == n]
            st = style(n.replace("1 DMRS: ", "").replace("2 DMRS: ", ""))
            if n.startswith("2 DMRS"):
                st["ls"] = "-."; st["color"] = "tab:green" if "LMMSE" in n else "tab:olive"
            ax.plot([float(r["snr_db"]) for r in sel],
                    [float(r["throughput_mbps_per_user"]) for r in sel], label=n, **st)
        ax.set_xlabel("SNR per RE (dB)"); ax.set_ylabel("Throughput per user (Mbit/s)")
        ax.set_title("Pilot overhead: 1 vs. 2 DMRS symbols, 8-18 m/s")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fig_dir / "dmrs_throughput.png", dpi=170); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", nargs="+", default=["bler", "speed", "dmrs"])
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="results/v2")
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if args.plot_only:
        summarize(out)
        plot(out)
        return
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    art = Path("artifacts")
    link = PUSCHLink(LinkConfig(), device=device)
    bank = ReceiverBank(link, build_spec(art, device))
    if "bler" in args.studies:
        study_bler(link, bank, (0.0, 2.0, 4.0, 6.0, 8.0, 12.0),
                   args.batches, args.batch_size, out)
    if "speed" in args.studies:
        bins = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30))
        study_speed(link, bank, 4.0, bins, args.batches // 2, args.batch_size, out)
    if "latency" in args.studies:
        out.mkdir(parents=True, exist_ok=True)
        study_latency(link, bank, out)
    if "dmrs" in args.studies:
        study_dmrs(art, device, (0.0, 2.0, 4.0, 6.0, 8.0, 12.0), args.batches // 2,
                   args.batch_size, out, bank)
    meta_path = out / f"metadata_{'_'.join(args.studies)}.json"
    meta_path.write_text(json.dumps({
        "receivers": list(bank.spec), "reference_for_mcnemar": REFERENCE,
        "seed": args.seed, "batches": args.batches, "batch_size": args.batch_size,
        "users_per_slot": link.config.num_users,
        "tbs_bits_1dmrs": int(link.pusch_configs[0].tb_size),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "sionna": sionna.__version__, "platform": platform.platform(),
        "lmmse_covariances": "estimated from 0-8 m/s training channels (artifacts/covariances_dmrs*.pt)",
        "blocks_per_point": {"bler": args.batches * args.batch_size * link.config.num_users,
                             "speed and dmrs": (args.batches // 2) * args.batch_size * link.config.num_users},
    }, indent=2))
    if (out / "bler.csv").exists():
        summarize(out)
    plot(out)


if __name__ == "__main__":
    main()
