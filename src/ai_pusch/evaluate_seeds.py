"""Seed robustness: channel NMSE of the CNN (on LS) trained with 3 seeds.

All seeds and the conventional LS/LMMSE estimators are evaluated on the
same held-out slots (8-18 m/s). Writes ``results/v2/seeds.csv``.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import torch

from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink


def main(batches: int = 12, batch_size: int = 16, out: str = "results/v2") -> None:
    torch.set_num_threads(2)
    torch.manual_seed(4242)
    link = PUSCHLink(LinkConfig(), device="cpu")
    models = {}
    for p in sorted(Path("artifacts").glob("cnn_ls_s*.pt")):
        ck = torch.load(p, weights_only=False)
        m = ChannelRefiner().eval()
        m.load_state_dict(ck["state_dict"])
        models[f"CNN on LS, seed {ck['seed']}"] = m
    rows = []
    speeds = (link.config.min_test_speed_mps, link.config.max_test_speed_mps)
    for ebno in (0.0, 4.0, 8.0, 16.0):
        err = {k: 0.0 for k in ["LS est.", "LMMSE est.", *models]}
        ref = 0.0
        for _ in range(batches):
            _, y, h, no, _ = link.sample_batch(batch_size, (ebno, ebno), speeds)
            with torch.inference_mode():
                h_ls, e_ls = link.ls_estimator(y, no)
                t = link.align_true_channel(h, h_ls)
                ests = {"LS est.": h_ls, "LMMSE est.": link.lmmse_estimator()(y, no)[0]}
                ests.update({k: m(h_ls, e_ls) for k, m in models.items()})
            ref += t.abs().pow(2).sum().item()
            for k, v in ests.items():
                err[k] += (v - t).abs().pow(2).sum().item()
        for k, v in err.items():
            rows.append({"ebno_db": ebno, "estimator": k,
                         "channel_nmse_db": 10 * math.log10(v / ref)})
        print(ebno, {k: round(10 * math.log10(v / ref), 2) for k, v in err.items()}, flush=True)
    path = Path(out) / "seeds.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
