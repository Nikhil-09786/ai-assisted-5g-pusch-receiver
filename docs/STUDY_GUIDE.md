# Study guide: explain the receiver from bits to bits

## The signal path

```text
Information bits
  -> 5G LDPC coding and rate matching
  -> QAM symbols
  -> OFDM resource grid with DMRS pilots
  -> multi-user MIMO channel and noise
  -> channel estimate from the pilots
  -> LMMSE MIMO detector and soft demapper
  -> LDPC decoder
  -> recovered information bits
```

The project changes the channel-estimation block. It keeps the rest of the receiver fixed so the comparison answers one question: did the CNN's channel estimate help the receiver?

## Five concepts to know

### 1. OFDM

OFDM splits a wideband signal into many narrow subcarriers. In a frequency-selective channel, different subcarriers can experience different attenuation and phase rotation. The receiver estimates those changes across the resource grid.

### 2. MIMO and CSI

With multiple transmit and receive antennas, each transmit-to-receive antenna pair has a channel coefficient. The channel matrix is often written as `H`. The received signal is approximately `y = Hx + n`, where `x` is the transmitted vector and `n` is noise. CSI is the receiver's estimate of `H`.

### 3. DMRS pilots and LS estimation

DMRS are known reference symbols placed in the PUSCH resource grid. At pilot positions, a simple least-squares estimate divides the received pilot by the known transmitted pilot. The receiver interpolates these samples across data positions.

### 4. The CNN refinement

The CNN receives the real and imaginary parts of the LS estimate plus its error-variance estimate. It predicts a small residual correction. During training, the simulated true channel is the target. During evaluation, the model does not receive the true channel.

### 5. Why BLER matters

BER is the fraction of incorrectly decoded bits. BLER is the fraction of transport blocks that contain at least one decoding error. A cellular link cares about successful blocks and delivered data, so BLER and goodput are more useful system-level outcomes than channel NMSE alone.

## Results you should be able to explain

- **NMSE:** `mean(|H_hat - H|^2) / mean(|H|^2)`. Lower is better.
- **BER:** incorrect decoded bits divided by transmitted information bits.
- **BLER:** failed transport blocks divided by transmitted transport blocks.
- **BLER confidence interval:** the CSV includes a two-sided 95% Wilson score interval. At 960 blocks per point, an observed zero failures is not evidence that the true BLER is zero; discuss its interval upper bound.
- **Goodput per slot:** information bits per block multiplied by the successful-block fraction.
- **Inference latency:** time for the learned estimator to process one batch of channel estimates. State the device, batch size, warm-up, and timing method.

## What would make a fair experiment?

1. Keep transmitter, channel, detector, decoder, and SNR points identical for each receiver.
2. Use disjoint channel realizations for training and evaluation.
3. Hold out at least one mobility range from training and report it separately.
4. Compare the CNN with LS and perfect CSI; the latter is a reference ceiling, not a fair deployable competitor.
5. Plot curves and save the raw CSV. Do not report only the best point.
6. Include a result where the CNN does not help, if that happens.

## Interview practice questions

1. What information is available at the receiver before it decodes the transport block?
2. Why does the receiver need DMRS pilots?
3. What assumptions does LS make? What extra information can an LMMSE estimator use?
4. What is the difference between channel estimation error and a bit error?
5. Why can NMSE improve without a similar BLER improvement?
6. Why is perfect CSI shown, and why is it not a deployable baseline?
7. How did you prevent leakage between training and test channels?
8. What happens when the test user moves faster than the training users?
9. What is an LLR and why does the LDPC decoder need soft input?
10. What is the model's cost in parameters and inference time?

## Strong answers to likely follow-ups

### What exactly did you build?

“I implemented a link-level experiment around a two-user PUSCH uplink in Sionna. My model is a small residual CNN inserted as a channel estimator before the otherwise fixed LMMSE detector and LDPC decoder. This lets me test whether pilot-derived LS estimates can be refined without changing the rest of the receiver.”

### What does the model see, and what is unavailable at inference?

“It sees the complex LS channel estimate, represented as real and imaginary channels, plus the logarithm of the LS error-variance map. The simulator's true channel is the supervised target during training and a reference for NMSE evaluation. It is not passed to the receiver during decoding.”

### Why use a residual output?

“The network predicts a correction added to the LS estimate. Its output layer starts at zero, so the initial model is exactly the LS estimator. The network must learn a correction supported by training data instead of replacing the baseline arbitrarily.”

### Why might better NMSE fail to improve BLER?

“NMSE averages channel error over resource elements. A small average improvement may not change the LLRs near the decoder's decision boundary, and a few poorly estimated resource elements can still cause a transport block failure. I therefore compare decoded BER and BLER as well as channel NMSE.”

### How did you separate training and evaluation?

“The training and evaluation use different random seeds and different user-speed ranges: training uses 0–8 m/s and evaluation uses 8–18 m/s. This checks a mobility shift, though it is not a complete guarantee against every form of scenario leakage. I also compare the receivers on the same generated batch at each Eb/N0.”

### What are the experiment's limitations?

“It is a small simulated link with four PRBs, a fixed receiver configuration, a limited number of Monte Carlo blocks, and a mobility-only shift. It does not demonstrate real-time deployment, standards certification, or performance on measured over-the-air channels. The perfect-CSI curve is only an upper-reference baseline.”

### How should you talk about results?

State the tested Eb/N0, held-out speed range, number of transport blocks per point, device, and latency method. Say whether the CNN changed NMSE and whether that translated into BLER or goodput. If it did not, report that honestly as a trade-off or negative result.

## Short project explanation

“I built a Sionna 5G NR PUSCH link-level experiment with two uplink users. I kept the conventional LMMSE detector and LDPC decoder fixed, then tested whether a residual CNN could refine pilot-based LS channel estimates. I compared NMSE, BER, BLER, goodput, and inference latency on held-out channel conditions.”

On the completed CPU run, you can add: “At 4 dB over 960 held-out blocks per receiver, the CNN receiver had 20 block errors (2.08%; 95% Wilson CI 1.35–3.20%) versus 85 for LS (8.85%; 7.22–10.82%). The CNN's channel-estimator latency was 13.18 ms p50 and 14.94 ms p95 on CPU; that excludes detection and decoding.” The 0 dB comparison also had non-overlapping per-receiver intervals, but both methods had high BLER. At 8–16 dB, the intervals overlap, so avoid claiming a clear BLER advantage there.

## Model size and latency (from the implementation)

The default `ChannelRefiner(width=32, depth=3)` has **56,962 trainable parameters** (about **222.5 KiB** of FP32 weights, excluding framework/runtime memory). The count comes from the input convolution, three two-convolution residual units, and the two-channel output convolution. You can verify it after installing the package:

```python
from ai_pusch.network import ChannelRefiner
model = ChannelRefiner()
print(sum(parameter.numel() for parameter in model.parameters()))
```

The evaluation measures the LS estimator plus CNN refiner on a batch of one PUSCH slot. It performs 8 warm-up passes and 40 timed repetitions, synchronizing CUDA around each timed pass when a GPU is active. The script records median (p50) and 95th-percentile latency. This excludes LMMSE detection and LDPC decoding, so describe it as **channel-estimator latency**, not end-to-end receiver latency. State the actual device from `run_metadata.json` with any reported value.

## Where to find each part in the code

- `src/ai_pusch/system.py`: PUSCH configuration, 3GPP UMi channel, DMRS-based LS estimator, receiver wiring, and topology reset when batch shape changes.
- `src/ai_pusch/network.py`: residual CNN and adapter that makes it callable as a Sionna channel estimator.
- `src/ai_pusch/train.py`: seeded simulation batches, NMSE loss, gradient clipping, and checkpoint save.
- `src/ai_pusch/evaluate.py`: shared evaluation batches, three receiver baselines, metrics aggregation, and estimator-only latency measurement.
- `src/ai_pusch/metrics.py`: NMSE, bit/block errors, CSV writing, and plots.
- `notebooks/project_walkthrough.ipynb`: runnable Colab path through setup, one link example, training, and evaluation.

## 60-second whiteboard explanation

Draw the path as `DMRS → LS channel estimate → residual CNN correction → LMMSE detector → LDPC decoder`. Mark the true channel as a training target and NMSE reference only; it is not an input to the CNN during inference. Then draw three evaluation curves: LS + LMMSE, CNN-refined LS + LMMSE, and perfect-CSI + LMMSE. Explain that perfect CSI is an ideal reference, while LS is the deployable baseline. Conclude with the measured result only after reading the CSV and plots; if NMSE improves but BLER does not, say so explicitly.


## Part 2: the neural demapper (LLR generation)

### The idea in one breath

After LMMSE equalization, each data RE gives an estimate `x_hat` of the transmitted 16-QAM symbol plus an effective noise variance `no_eff`. A demapper turns that into four LLRs, `LLR = ln(P(b=1)/P(b=0))`. The sign is the bit decision and the magnitude is the confidence. The LDPC decoder relies on that confidence, so **over-confident wrong LLRs are worse than uncertain ones.**

Max-log and APP demappers assume the remaining error is Gaussian with variance `no_eff`. With one DMRS at symbol 2 and users at 8–18 m/s, the channel drifts after the pilot. That drift is not included in `no_eff`, so late symbols get LLRs that are too confident. The MLP sees the same `x_hat` and `no_eff`, plus how far the symbol is from the DMRS, and learns to scale its confidence correctly.

### Concepts to know

- **LLR:** `ln(P(b=1|y)/P(b=0|y))`. In Sionna, a positive value means bit 1.
- **Max-log vs APP:** APP sums over every constellation point; max-log keeps only the nearest point for each bit value. They matched here, which shows the approximation was not the problem.
- **Bit-metric decoding / BCE loss:** training on binary cross-entropy between LLRs and true bits gives LLRs that are calibrated probabilities. That is exactly what a soft-input decoder needs.
- **BMI (bitwise mutual information):** `1 − E[log2(1 + exp(−(2b−1)·LLR))]`. It is 1 for perfect LLRs and 0 for useless ones. It is negative when LLRs are confidently wrong. It measures LLR quality without running the decoder.
- **Channel ageing:** the channel at symbol 13 is not the channel at the DMRS. Doppler at 18 m/s and 3.5 GHz is about 210 Hz. More DMRS symbols (`additional_position`) would reduce the problem, at the cost of pilot overhead.

### Interview answers

**Why not just use the APP demapper?**
"I tried it as a baseline. APP and max-log gave identical BLER and BMI, because the loss came from the noise model, not the approximation. The learned demapper fixes the model mismatch."

**How do you know the gain comes from ageing and not something else?**
"I measured BMI per OFDM symbol. At the DMRS, all demappers were equal (≈0.93 at 8 dB). Eleven symbols later, max-log dropped to 0.44 while the MLP kept 0.72. At 16 dB, max-log BMI on those symbols was negative: high SNR makes it even more over-confident. That's why LS + max-log BLER flattened at high Eb/N0."

**Why did the demapper not clearly help after the CNN estimator?**
"The CNN already reduces the estimation error the demapper corrects. Training the demapper behind the CNN did not resolve it either. With 960 blocks per point the intervals overlap, so I report it as unclear rather than as a gain. A joint fine-tune of estimator and demapper is the next experiment."

**What's the cost?**
"4,740 parameters, one small MLP shared by every resource element. On CPU, equalization plus LLR generation took 2.07 ms p50 per slot, versus 2.77 ms for Sionna's max-log demapper. That excludes channel estimation and decoding."

**What would you do with more time?**
"Use more test blocks or a paired test such as McNemar on identical slots, check other MCS levels and DMRS configurations, train the estimator and demapper jointly, and check robustness to speeds above 18 m/s."

### Where it lives in code

- `src/ai_pusch/demapper.py`: DMRS-distance feature, `NeuralDemapper`, and `EqualizerDemapperDetector`. The detector drops into Sionna's `PUSCHReceiver`; with `"maxlog"` it reproduces Sionna's default detector exactly.
- `src/ai_pusch/train_demapper.py`: BCE training against scrambled coded bits, optionally behind the CNN estimator.
- `src/ai_pusch/evaluate_demapper.py`: seven receivers on shared slots, per-symbol BMI, latency, plots.


## v2: what changed and what to say about it

### Why add LMMSE estimation?

LS on the DMRS + linear interpolation ignores two things a classical receiver can know: how the channel is correlated **across subcarriers** (from the delay spread) and **across OFDM symbols** (from the Doppler). LMMSE uses both covariances, `h_hat = R_hp (R_pp + σ²I)^-1 h_p`, and is the textbook optimal linear estimator. An AI estimator that doesn't beat LMMSE hasn't proven much. The covariances here are measured from the **training** channels (0–8 m/s), so LMMSE and the CNN get the same information.

### The key results, in one breath

- LMMSE beats LS by 2.4 dB at 10% BLER. Most of v1's "AI gain" was really "better than LS".
- CNN on LMMSE beats LMMSE by about 0.3 dB, significantly at 0–4 dB.
- CNN on LS matches LMMSE with no channel statistics, at half the CPU latency.
- Above 6 dB, every receiver has a 1–1.5% error floor and perfect CSI has none. That's channel ageing over the slot with only one DMRS.
- The neural demapper helps only at 20–30 m/s, where LMMSE's error variance is 2–6× too small, so its LLRs are over-confident.
- A second DMRS symbol beats every 1-DMRS receiver at low SNR. From about 4 dB the two are equivalent on throughput.

### Concepts to know cold

- **McNemar's test:** both receivers decode the same blocks. Only the blocks where exactly one fails carry information about which is better. Under "no difference" those split 50/50, so the test is a binomial test on the discordant pairs. It's far more sensitive than comparing two BLERs with separate intervals.
- **Why compare DMRS configurations at equal SNR, not Eb/N0:** Eb/N0 counts energy per *information* bit, so it already charges for pilot overhead. Equal per-RE SNR means equal physical noise, which is the honest comparison.
- **Why TBS didn't shrink with a second DMRS:** NR's TBS formula caps usable REs at 156 per PRB. With 4 PRBs both configurations hit the cap, so the extra pilots increase the effective code rate instead of shrinking the block.
- **Error floor:** with a single front-loaded DMRS, the estimate is effectively frozen at symbol 2. At 8–18 m/s the channel moves during the slot, so a few blocks fail even at high SNR. More pilots or prediction across slots would fix this; a better per-slot estimator can't.

### Likely interview questions

1. "Your v1 claimed a 6.8-point BLER gain. Is that real?" → It's real against LS, but LS is a weak baseline. Against LMMSE the gain is about 0.3 dB. Tell this story yourself, before you're asked.
2. "Why does the CNN fail at 0 dB SNR in the DMRS study?" → That's about −3 dB Eb/N0, below its 0–16 dB training range. Learned models extrapolate poorly; LMMSE degrades gracefully.
3. "When would you still prefer the CNN to LMMSE?" → When covariances are unknown or change quickly, or when latency matters (half the CPU time here). The caveat is that LMMSE filters can be precomputed in a product.
4. "Why did the neural demapper help only at high speed?" → Its whole job is to correct a wrong noise model. At low speed LMMSE's error model is roughly right, so there's nothing to fix.
