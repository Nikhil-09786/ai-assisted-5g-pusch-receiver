# Robust AI-Assisted 5G NR PUSCH Receiver

An independently implemented, reproducible study of a small residual CNN for refining pilot-based channel estimates in a simulated multi-user 5G NR uplink. The project compares the learned estimator with a conventional LS channel-estimation baseline and reports channel NMSE, BER, BLER, goodput per slot, and inference latency.

## Research question

Can a compact CNN refine LS channel estimates enough to improve decoded-block reliability in a two-user PUSCH link under changing channel conditions, at a reasonable inference cost?

This repository does not claim a new neural-receiver architecture. The contribution is the experiment: a controlled, reproducible comparison on a defined 5G NR PUSCH setup, with held-out channel/mobility conditions and full reporting of gains and trade-offs.

## What is included

- Sionna PUSCH transmitter/receiver setup with two uplink users and a multi-antenna base-station receiver.
- A residual CNN channel refiner that receives the LS estimate and estimated error variance.
- Training against simulator channel ground truth; at inference the model receives only the pilot-derived estimate and error variance.
- Baselines for LS channel estimation with LMMSE detection and perfect CSI as a reference ceiling.
- SNR-sweep evaluation for NMSE, BER, BLER with 95% Wilson confidence intervals, goodput, and channel-estimator latency.
- A Colab walkthrough, study guide, interview questions, and an evidence-based resume bullet template.

The 5G NR PUSCH implementation uses the PHY subset supported by Sionna. It is a link-level simulation, not a complete 5G stack or a product-ready receiver.

## Run it

The easiest route is Google Colab. Open `notebooks/project_walkthrough.ipynb` with Colab after this repository is public, then run the cells from top to bottom. The notebook installs the pinned dependencies, clones this repository into the runtime, trains the CNN, and runs the evaluation sweep.

For a local Linux setup, use Python 3.11 or newer. Install a PyTorch build that matches your machine first (CPU or CUDA), then install this package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -e .
python -m ai_pusch.train --steps 300 --batch-size 16
python -m ai_pusch.evaluate --checkpoint artifacts/channel_refiner.pt
```

Install a PyTorch build that matches your machine using the [official PyTorch selector](https://pytorch.org/get-started/locally/). On Colab, the notebook clones the `codex/eval-inference-mode` working branch, installs the package, trains, and evaluates. The first run can take several minutes. Use smaller step counts to check the setup; use the full settings for reportable results.

## Reproducibility

- Training seed: `2026`; evaluation seed: `2718`.
- Default training: 300 steps with batch size 16 and user speeds from 0–8 m/s.
- Default evaluation: 60 batches × batch size 8 × 2 users = 960 transport blocks per receiver at each Eb/N0 point. The test speed range is 8–18 m/s.
- The simulator ground-truth channel is used as the training target and for evaluation NMSE only. Receiver inference uses pilot-based LS estimates and error variance.
- The successful run's `results/metrics.csv` and `results/run_metadata.json` are committed on this branch. The plotted figures are in the linked Actions artifact.

These settings define a small link-level study, not a statistically exhaustive reliability qualification. At 960 blocks per point, report the denominator and 95% Wilson interval; avoid strong claims about very low BLER.

## Results and claims

The full CPU evaluation was run on the `codex/eval-inference-mode` branch using Python 3.11.18, PyTorch 2.15.0+cpu, and Sionna 2.2.1. It used 300 training steps (seed 2026) and 960 held-out transport blocks per receiver and Eb/N0 point (evaluation seed 2718; user speeds 8–18 m/s). At 4 dB:

| Receiver | Block errors / blocks | BLER (95% Wilson interval) | Channel NMSE | Goodput (bits/slot/user) |
| --- | ---: | ---: | ---: | ---: |
| LS + LMMSE | 85 / 960 | 8.85% (7.22–10.82%) | 0.1294 | 1,232.3 |
| CNN-refined LS + LMMSE | 20 / 960 | 2.08% (1.35–3.20%) | 0.0677 | 1,323.8 |
| Perfect CSI + LMMSE | 0 / 960 | 0.00% (0.00–0.40%) | — | 1,352.0 |

At this point, the CNN receiver's observed BLER was 6.77 percentage points lower than LS, and its measured goodput was 7.4% higher. Across all five Eb/N0 points, the CNN had lower observed NMSE and BLER than LS; at 8–16 dB, the 95% per-receiver Wilson intervals overlap, so avoid claiming a clear BLER advantage there. These are simulated results from a four-PRB link with a mobility shift, not an over-the-air or product receiver result.

The CNN estimator took 13.18 ms p50 and 14.94 ms p95 per one-slot batch on CPU. This times the LS estimator plus CNN refiner only; it excludes LMMSE detection and LDPC decoding. The perfect-CSI receiver is an ideal reference, not a deployable method. At 960 blocks per point, zero observed errors still has a nonzero confidence bound.

The tracked [metrics CSV](results/metrics.csv) and [run metadata](results/run_metadata.json) preserve all five operating points. Download the plots from the [successful GitHub Actions run](https://github.com/Nikhil-09786/ai-assisted-5g-pusch-receiver/actions/runs/49125417779); its artifact is retained for 30 days. Quote the scope, denominator, device, and estimator-only latency method alongside these numbers.

## Project structure

```text
src/ai_pusch/       Sionna link, CNN, training, evaluation
notebooks/          Colab walkthrough
docs/               Study guide, interview prep, resume template
results/            Generated CSV files and plots (not committed by default)
```

## References

- NVIDIA, [Sionna 5G NR PUSCH tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/5G_NR_PUSCH.html)
- NVIDIA, [Sionna neural receiver tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Neural_Receiver.html)
- Cammerer et al., [A Neural Receiver for 5G NR Multi-user MIMO](https://arxiv.org/abs/2312.02601)
- NVIDIA, [Sionna documentation](https://nvlabs.github.io/sionna/)

The code in this repository is written for this experiment and uses Sionna as a simulation library. The references are background and API guidance, not code sources to copy into this repository.

## License

MIT. See [LICENSE](LICENSE).

