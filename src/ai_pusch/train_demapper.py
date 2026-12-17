"""Train the neural demapper on LS (or CNN-refined) channel estimates.

The model sees only what a real receiver sees: the LMMSE-equalized symbols,
their effective noise variance, and each symbol's distance from the DMRS. The
labels are the transmitted (scrambled) LDPC codeword bits, which a simulator
knows and a receiver does not. The loss is binary cross-entropy on the LLRs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from .demapper import NeuralDemapper
from .metrics import bitwise_mutual_information
from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink


def train(
    steps: int = 1500,
    batch_size: int = 16,
    learning_rate: float = 2e-3,
    output: str | Path = "artifacts/neural_demapper.pt",
    seed: int = 2027,
    cnn_checkpoint: str | Path | None = None,
    base: str = "ls",
) -> Path:
    """Train on LS estimates, or on CNN-refined ones if ``cnn_checkpoint``.

    LLR statistics depend on the channel-estimation error, so a demapper is
    matched to the estimator it was trained behind.
    """
    torch.manual_seed(seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    link = PUSCHLink(LinkConfig(), device=device)
    refiner = None
    if cnn_checkpoint is not None:
        state = torch.load(cnn_checkpoint, map_location=device, weights_only=False)
        refiner = ChannelRefiner().to(device).eval()
        refiner.load_state_dict(state["state_dict"])
        refiner.requires_grad_(False)
        base = state.get("base_estimator", base)
    base_estimator = link.base_estimator(base)
    model = NeuralDemapper(link.num_bits_per_symbol).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    # Conventional LLRs on the same batches, for a running comparison.
    reference = link.make_detector("maxlog")
    neural = link.make_detector(model)
    layer_demapper = link.baseline_receiver._layer_demapper

    model.train()
    for step in range(1, steps + 1):
        bits, y, _, no, _ = link.sample_batch(
            batch_size,
            ebno_range_db=(0.0, 16.0),
            speed_range_mps=(
                link.config.min_training_speed_mps,
                link.config.max_training_speed_mps,
            ),
        )
        with torch.no_grad():
            h_ls, err_var = base_estimator(y, no)
            if refiner is not None:
                h_ls = refiner(h_ls, err_var)
            coded = link.coded_bits(bits)
        llr = layer_demapper(neural(y, h_ls, err_var, no))
        signs = 2.0 * coded.to(llr.dtype) - 1.0
        loss = torch.nn.functional.softplus(-signs * llr).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 100 == 0 or step == steps:
            with torch.no_grad():
                ref_llr = layer_demapper(reference(y, h_ls, err_var, no))
                ref_bmi = bitwise_mutual_information(ref_llr, coded)
            print(
                f"step={step:04d}/{steps} "
                f"neural_bmi={1.0 - loss.item() / math.log(2.0):.4f} "
                f"maxlog_bmi={ref_bmi:.4f}",
                flush=True,
            )

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_bits_per_symbol": link.num_bits_per_symbol,
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "link_config": link.config.__dict__,
            "device_used_for_training": device,
            "trained_behind": ("cnn on " if refiner is not None else "") + base,
            "base_estimator": base,
            "cnn_checkpoint": str(cnn_checkpoint) if cnn_checkpoint else None,
            "num_parameters": sum(p.numel() for p in model.parameters()),
        },
        output_path,
    )
    print(f"Saved checkpoint: {output_path.resolve()}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--output", default="artifacts/neural_demapper.pt")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--cnn-checkpoint",
        default=None,
        help="train behind this CNN (its base estimator is used under it)",
    )
    parser.add_argument("--base", choices=["ls", "lmmse"], default="ls")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        args.steps,
        args.batch_size,
        args.learning_rate,
        args.output,
        args.seed,
        args.cnn_checkpoint,
        args.base,
    )


if __name__ == "__main__":
    main()
