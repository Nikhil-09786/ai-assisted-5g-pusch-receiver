"""Train the CNN channel-refinement block."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .metrics import channel_nmse
from .network import ChannelRefiner
from .system import LinkConfig, PUSCHLink


def train(
    steps: int = 300,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    output: str | Path = "artifacts/channel_refiner.pt",
    seed: int = 2026,
    base: str = "ls",
) -> Path:
    """Train the CNN to refine the ``base`` estimate ("ls" or "lmmse")."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    link = PUSCHLink(LinkConfig(), device=device)
    refiner = ChannelRefiner().to(device)
    base_estimator = link.base_estimator(base)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=learning_rate)

    refiner.train()
    for step in range(1, steps + 1):
        _, y, h_true, no, _ = link.sample_batch(
            batch_size,
            ebno_range_db=(0.0, 16.0),
            speed_range_mps=(
                link.config.min_training_speed_mps,
                link.config.max_training_speed_mps,
            ),
        )
        with torch.no_grad():
            h_ls, err_var = base_estimator(y, no)
        h_target = link.align_true_channel(h_true, h_ls)
        h_refined = refiner(h_ls, err_var)
        loss = channel_nmse(h_refined, h_target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), max_norm=5.0)
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == steps:
            ls_nmse = channel_nmse(h_ls, h_target).item()
            print(
                f"step={step:04d}/{steps} "
                f"loss_nmse={loss.item():.6f} "
                f"ls_nmse={ls_nmse:.6f}"
            )

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": refiner.state_dict(),
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "base_estimator": base,
            "link_config": link.config.__dict__,
            "device_used_for_training": device,
        },
        output_path,
    )
    print(f"Saved checkpoint: {output_path.resolve()}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output", default="artifacts/channel_refiner.pt")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--base", choices=["ls", "lmmse"], default="ls",
                        help="estimate the CNN refines")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output=args.output,
        seed=args.seed,
        base=args.base,
    )


if __name__ == "__main__":
    main()
