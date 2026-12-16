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

## Extension: learned LLR generation (neural demapper)

**Research question:** after LMMSE equalization, can a small learned demapper produce better bit LLRs than the conventional max-log or exact (APP) demapper, and does that reduce BLER?

**Why it can help.** The link has one front-loaded DMRS symbol, so the channel estimate is held over the slot. At 8–18 m/s the channel drifts, and that ageing error is missing from the noise variance the equalizer reports. Conventional demappers trust that variance, so symbols far from the pilot get over-confident LLRs. The neural demapper is a 4,740-parameter MLP. Its inputs are the scaled equalized symbol, log noise variance, and distance from the DMRS; its outputs are one LLR per bit. It is trained with binary cross-entropy against the transmitted coded bits. The equalizer, layer demapper and LDPC decoder are unchanged, so BLER changes come only from the LLRs.

**Setup.** Same link, same held-out 8–18 m/s test conditions, and 960 transport blocks per receiver per point. The demapper trained for 1,500 steps on 0–8 m/s (seed 2027). A second copy was trained behind the CNN estimator. The CNN was retrained for this study on a different CPU machine (300 steps, seed 2026), so the CNN numbers below are a separate run from the table above. Results are in `results/demapper/` (metrics, per-symbol BMI, metadata, figures).

| Receiver | 0 dB BLER | 4 dB | 8 dB | 12 dB | 16 dB | 8–16 dB pooled (2,880 blocks) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS + max-log (Sionna default) | 72.7% | 10.8% | 2.40% | 1.98% | 1.56% | 1.98% (1.53–2.56%) |
| LS + APP | 72.5% | 10.8% | 2.50% | 2.08% | 1.56% | — |
| **LS + neural demapper** | **51.5%** | **7.60%** | **1.35%** | **1.04%** | **0.52%** | **0.97% (0.67–1.40%)** |
| CNN est. + max-log | 21.4% | 3.44% | 1.04% | 0.73% | 0.94% | 0.90% (0.62–1.32%) |
| CNN est. + neural demapper (CNN-trained) | 25.4% | 3.23% | 0.83% | 0.42% | 0.52% | 0.59% (0.37–0.94%) |
| Perfect CSI + max-log | 0.31% | 0% | 0% | 0% | 0% | — |

Parentheses are 95% Wilson intervals. Per-point intervals are in `results/demapper/metrics.csv`.

**What the results show**

- **Behind the LS estimator, the neural demapper had lower BLER at every Eb/N0 point.** Per-receiver intervals separate clearly at 0 dB (48.3–54.6% vs 69.8–75.4%) and on the pooled 8–16 dB points. At 4–16 dB individually, the intervals overlap. An earlier independent run of the same evaluation (different test seed stream) gave the same direction at all five points.
- **APP ≈ max-log.** The max-log approximation is not the bottleneck; the wrong noise-variance assumption is.
- **Ageing explains the gain.** At 8 dB, bitwise mutual information (BMI) for symbols 11 positions after the DMRS is 0.44 for max-log and 0.72 for the neural demapper; at the DMRS they are equal (0.93). At 16 dB, max-log BMI on those late symbols is negative (−1.36): the LLRs are confidently wrong, which is worse than no information. This is why LS + max-log BLER stops improving at high Eb/N0. See `results/demapper/figures/bmi_vs_dmrs_distance.png`.
- **Behind the CNN estimator, the demapper's extra benefit is unclear.** Its BLER was lower from 4–16 dB but higher at 0 dB, and every interval overlaps. Training the demapper behind the CNN did not clearly change this. The CNN already removes much of the error the demapper corrects.
- **Cost.** LMMSE equalization plus LLR generation for one two-user slot on CPU took 2.07 ms p50 with the MLP and 2.77 ms p50 with Sionna's max-log demapper. Both exclude channel estimation and LDPC decoding. The MLP has 4,740 parameters.

Reproduce:

```bash
python -m ai_pusch.train --steps 300 --batch-size 16
python -m ai_pusch.train_demapper --steps 1500
python -m ai_pusch.train_demapper --steps 1500 --cnn-checkpoint artifacts/channel_refiner.pt --output artifacts/neural_demapper_cnn.pt
python -m ai_pusch.evaluate_demapper --batches 60 --batch-size 8 --output-dir results/demapper
```

## Project structure

```text
src/ai_pusch/       Sionna link, CNN estimator, neural demapper, training, evaluation
notebooks/          Colab walkthrough
docs/               Study guide, interview prep, resume template
results/            Committed CSVs and metadata; results/demapper/ also has figures
```

## References

- NVIDIA, [Sionna 5G NR PUSCH tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/5G_NR_PUSCH.html)
- NVIDIA, [Sionna neural receiver tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Neural_Receiver.html)
- Cammerer et al., [A Neural Receiver for 5G NR Multi-user MIMO](https://arxiv.org/abs/2312.02601)
- NVIDIA, [Sionna documentation](https://nvlabs.github.io/sionna/)

The code in this repository is written for this experiment and uses Sionna as a simulation library. The references are background and API guidance, not code sources to copy into this repository.

## License

MIT. See [LICENSE](LICENSE).

