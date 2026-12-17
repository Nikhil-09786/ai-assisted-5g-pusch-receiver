# Robust AI-Assisted 5G NR PUSCH Receiver

An independently implemented, reproducible study of AI receiver blocks in a simulated two-user 5G NR uplink (PUSCH): a residual CNN for channel estimation and a neural demapper for LLR generation. Both are benchmarked against conventional receivers, including **LMMSE channel estimation**, with paired statistics. The study reports BLER, throughput, channel NMSE, speed robustness, pilot-overhead trade-offs and latency.

> **v2 (current):** all receivers re-evaluated against a fair LMMSE baseline on shared slots. See [Results v2](#results-v2-fair-baseline-paired-evaluation). The v1 results further down compared against LS only and overstate the AI gain; they are kept for transparency.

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

v2 study (several hours on a 2-core CPU; a GPU is much faster):

```bash
python -m ai_pusch.train --steps 1500 --base ls    --seed 2026 --output artifacts/cnn_ls_s2026.pt
python -m ai_pusch.train --steps 1000 --base lmmse --seed 2026 --output artifacts/cnn_lmmse_s2026.pt
python -m ai_pusch.train_demapper --base lmmse --steps 1500 --output artifacts/demapper_v2.pt
python -m ai_pusch.evaluate_all --studies bler                # 960 blocks per point
python -m ai_pusch.evaluate_all --studies speed dmrs latency
python -m ai_pusch.train --steps 1500 --seed 2027 --output artifacts/cnn_ls_s2027.pt   # seed study
python -m ai_pusch.train --steps 1500 --seed 2028 --output artifacts/cnn_ls_s2028.pt
python -m ai_pusch.evaluate_seeds
pytest -q tests
```

Install a PyTorch build that matches your machine using the [official PyTorch selector](https://pytorch.org/get-started/locally/). On Colab, the notebook clones the `codex/eval-inference-mode` working branch, installs the package, trains, and evaluates. The first run can take several minutes. Use smaller step counts to check the setup; use the full settings for reportable results.

## Reproducibility

- Training seed: `2026`; evaluation seed: `2718`.
- Default training: 300 steps with batch size 16 and user speeds from 0–8 m/s.
- Default evaluation: 60 batches × batch size 8 × 2 users = 960 transport blocks per receiver at each Eb/N0 point. The test speed range is 8–18 m/s.
- The simulator ground-truth channel is used as the training target and for evaluation NMSE only. Receiver inference uses pilot-based LS estimates and error variance.
- The successful run's `results/metrics.csv` and `results/run_metadata.json` are committed on this branch. The plotted figures are in the linked Actions artifact.

These settings define a small link-level study, not a statistically exhaustive reliability qualification. At 960 blocks per point, report the denominator and 95% Wilson interval; avoid strong claims about very low BLER.

## Results v2: fair baseline, paired evaluation

**Setup.** Two users, 4 PRBs, 16-QAM (code rate 0.54, TBS 1,352 bits), one front-loaded DMRS symbol, 3GPP UMi channel, and a 2 × 2 dual-polarized gNB array (8 antennas). Training uses 0–8 m/s; testing uses held-out 8–18 m/s. Every receiver processes **the same received slots**: 960 transport blocks per Eb/N0 point, 480 per speed bin or SNR point. Differences are tested against LMMSE with **McNemar's exact paired test**. Code: `src/ai_pusch/evaluate_all.py`; results: `results/v2/`.

Receivers:
- **LS est.:** the v1 baseline (LS + linear interpolation).
- **LMMSE est.:** Sionna's `PUSCHLMMSEChannelEstimator`, with time/frequency covariances measured from the same 0–8 m/s training channels the CNN sees (`lmmse.py`).
- **CNN on LS / CNN on LMMSE:** the 57k-parameter residual CNN refines that estimate (1,500 / 1,000 training steps).
- **LMMSE + neural demapper:** a 4.7k-parameter MLP that produces LLRs, trained behind LMMSE.
- **Perfect CSI:** the upper bound.

Every receiver uses the same LMMSE MIMO detection and LDPC decoding.

### BLER vs. Eb/N0 (held-out 8–18 m/s)

![BLER, all receivers](results/v2/figures/bler_all.png)

| Receiver | Eb/N0 for 10% BLER | Errors at 0 dB | Errors at 4 dB | Channel NMSE at 4 dB |
| --- | ---: | ---: | ---: | ---: |
| LS est. | 4.08 dB | 721 / 960 | 100 / 960 | −8.86 dB |
| **LMMSE est. (conventional)** | **1.69 dB** | 225 | 30 | −11.69 dB |
| CNN on LS | 1.65 dB | 239 (p = 0.08) | **19 (p = 0.003)** | −11.82 dB |
| **CNN on LMMSE** | **1.35 dB** | **201 (p = 2 × 10⁻⁵)** | 22 (p = 0.008) | −12.14 dB |
| LMMSE + neural demapper | 1.62 dB | 232 (p = 0.31) | 25 (p = 0.06) | −11.69 dB |
| Perfect CSI | < 0 dB | 17 | 0 | — |

p-values are McNemar's paired test against LMMSE. The 10% points are interpolated between simulated points 2 dB apart. Full table, with Wilson intervals and goodput: `results/v2/bler.csv` and `summary.csv`.

What this shows:
- **Most of v1's gain came from the weak baseline.** LMMSE alone needs 2.4 dB less Eb/N0 than LS for 10% BLER.
- **AI still adds a real but smaller gain.** CNN on LMMSE is significantly better than LMMSE at 0, 2 and 4 dB (about 0.3 dB at 10% BLER). CNN on LS matches LMMSE and needs no channel statistics.
- **Above 6 dB, every realistic receiver flattens at about 1–1.5% BLER, while perfect CSI is error-free.** With one DMRS symbol, the channel changes during the slot and no estimator can see that from the pilot alone. Differences there are not significant.
- **The three CNN training seeds agree within 0.07 dB channel NMSE** at every SNR (`results/v2/seeds.csv`).

### BLER vs. speed (Eb/N0 = 4 dB)

![BLER vs speed](results/v2/figures/bler_vs_speed.png)

- BLER rises with speed for every receiver; at 25–30 m/s, LMMSE reaches 37%. Perfect CSI had no errors in any bin, so the loss is entirely channel-estimation/ageing error.
- **The neural demapper helps most where LMMSE's error model is most wrong: high speed, far beyond its 0–8 m/s training.** At 25–30 m/s it had 159 vs 176 block errors (p = 1.5 × 10⁻⁵), and at 20–25 m/s 74 vs 85 (p = 0.003). LMMSE's own error-variance estimate is 2–6× too optimistic at these speeds, so its LLRs are over-confident; the demapper corrects that.
- **CNN on LS is significantly better than LMMSE** at 10–15 m/s (6 vs 12, p = 0.03) and 25–30 m/s (164 vs 176, p = 0.01).

### Pilot overhead: 1 DMRS + AI vs. 2 DMRS

![DMRS throughput](results/v2/figures/dmrs_throughput.png)

A second DMRS symbol (at OFDM symbol 11) lets a conventional receiver track the channel across the slot. It costs 24 data REs (648 → 624). NR's TBS formula caps REs at 156 per PRB, so the transport block stays at 1,352 bits and the cost appears as a **higher code rate**. Throughput is compared at **equal per-RE SNR** (Eb/N0 would hide the pilot cost), 480 blocks per point (`results/v2/dmrs_overhead.csv`).

| SNR | 1 DMRS: LMMSE | 1 DMRS: best AI | 2 DMRS: LMMSE |
| ---: | ---: | ---: | ---: |
| 2 dB | 1.83 Mbit/s | 1.90 (CNN on LMMSE) | **2.25** |
| 4 dB | 2.47 | 2.51 (CNN on LS) | 2.52 |
| 6 dB | 2.61 | 2.64 (CNN on LMMSE) | 2.67 |

- **At low SNR, the second pilot wins clearly.** It averages noise and tracks the channel, and AI on a single pilot can't recover information that was never sent.
- **From about 4 dB, 1 DMRS + AI is within the confidence intervals of 2 DMRS + LMMSE.** So AI does not let you drop the pilot at low SNR, but at moderate SNR the two configurations perform about the same.
- **CNN on LS fails below its training SNR range.** At 0 dB SNR (≈ −3 dB Eb/N0, below the 0–16 dB it was trained on) it had 93% BLER vs 76% for LMMSE. LMMSE degrades gracefully; the CNN does not.

### Complexity and latency

| Channel estimation stage (one slot, 2 users, CPU, batch 1) | p50 | p95 |
| --- | ---: | ---: |
| LS | 1.2 ms | 1.4 ms |
| LMMSE (Sionna) | 23.6 ms | 26.4 ms |
| CNN on LS (56,962 parameters) | 12.4 ms | 16.2 ms |
| CNN on LMMSE | 43.3 ms | 46.1 ms |

The CNN on LS matches LMMSE's accuracy at about half its latency here, without needing channel statistics. Sionna's LMMSE is a general research implementation; a product would precompute its filters, so treat this as indicative (`results/v2/latency.json`).

### Bottom line for v2

| Claim | Status |
| --- | --- |
| AI beats LS channel estimation | True, but LS is a weak baseline |
| AI beats LMMSE channel estimation | Yes, modestly (~0.3 dB with CNN on LMMSE), significant at low SNR |
| CNN matches LMMSE without channel statistics, at half the latency | Yes, in this setup |
| Neural demapper helps | Only at high speed (20–30 m/s), where LMMSE's LLRs are over-confident |
| AI replaces a second DMRS symbol | No at low SNR; about equivalent from ~4 dB |

## Results v1 (superseded: LS-only baseline)

The section below is the original study. It compares the CNN with LS only, which v2 shows is a weak baseline. Kept as the record of the first experiment.

The full CPU evaluation was run on the `codex/eval-inference-mode` branch using Python 3.11.18, PyTorch 2.15.0+cpu, and Sionna 2.2.1. It used 300 training steps (seed 2026) and 960 held-out transport blocks per receiver and Eb/N0 point (evaluation seed 2718; user speeds 8–18 m/s). At 4 dB:

| Receiver | Block errors / blocks | BLER (95% Wilson interval) | Channel NMSE | Goodput (bits/slot/user) |
| --- | ---: | ---: | ---: | ---: |
| LS + LMMSE | 85 / 960 | 8.85% (7.22–10.82%) | 0.1294 | 1,232.3 |
| CNN-refined LS + LMMSE | 20 / 960 | 2.08% (1.35–3.20%) | 0.0677 | 1,323.8 |
| Perfect CSI + LMMSE | 0 / 960 | 0.00% (0.00–0.40%) | — | 1,352.0 |

At this point, the CNN receiver's observed BLER was 6.77 percentage points lower than LS, and its measured goodput was 7.4% higher. Across all five Eb/N0 points, the CNN had lower observed NMSE and BLER than LS; at 8–16 dB, the 95% per-receiver Wilson intervals overlap, so avoid claiming a clear BLER advantage there. These are simulated results from a four-PRB link with a mobility shift, not an over-the-air or product receiver result.

The CNN estimator took 13.18 ms p50 and 14.94 ms p95 per one-slot batch on CPU. This times the LS estimator plus CNN refiner only; it excludes LMMSE detection and LDPC decoding. The perfect-CSI receiver is an ideal reference, not a deployable method. At 960 blocks per point, zero observed errors still has a nonzero confidence bound.

The tracked [metrics CSV](results/metrics.csv) and [run metadata](results/run_metadata.json) preserve all five operating points. Download the plots from the [successful GitHub Actions run](https://github.com/Nikhil-09786/ai-assisted-5g-pusch-receiver/actions/runs/49125417779); its artifact is retained for 30 days. Quote the scope, denominator, device, and estimator-only latency method alongside these numbers.

## Extension v1: learned LLR generation (neural demapper)

> Superseded by v2 for the LMMSE comparison. Against LS the demapper helped at all Eb/N0; against LMMSE its benefit is limited to high speeds (see v2).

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
src/ai_pusch/       Sionna link, LMMSE baseline, CNN estimator, neural demapper, training, evaluation
tests/              Unit tests (run in CI on every push)
notebooks/          Colab walkthrough
docs/               Study guide, interview prep, resume template
results/v2/         Current results: CSVs, figures, metadata
results/            v1 results (metrics.csv) and results/demapper/
```

## References

- NVIDIA, [Sionna 5G NR PUSCH tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/5G_NR_PUSCH.html)
- NVIDIA, [Sionna neural receiver tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Neural_Receiver.html)
- Cammerer et al., [A Neural Receiver for 5G NR Multi-user MIMO](https://arxiv.org/abs/2312.02601)
- NVIDIA, [Sionna documentation](https://nvlabs.github.io/sionna/)

The code in this repository is written for this experiment and uses Sionna as a simulation library. The references are background and API guidance, not code sources to copy into this repository.

## License

MIT. See [LICENSE](LICENSE).

