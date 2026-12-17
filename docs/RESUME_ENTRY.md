# Resume entry (v2, current)

**AI-Assisted 5G NR PUSCH Receiver** | Python, PyTorch, NVIDIA Sionna | [github.com/Nikhil-09786/ai-assisted-5g-pusch-receiver](https://github.com/Nikhil-09786/ai-assisted-5g-pusch-receiver)

- Built a two-user 5G NR PUSCH link-level testbed (DMRS, 3GPP UMi, LMMSE detection, LDPC) benchmarking AI receiver blocks against LS and LMMSE channel estimation with McNemar paired tests on held-out 8–18 m/s mobility.
- Trained a 57k-parameter residual CNN on top of LMMSE estimation that cut the Eb/N0 needed for 10% BLER by ~0.3 dB vs. LMMSE (significant at 0–4 dB, p ≤ 0.008); CNN on LS matched LMMSE at half its CPU latency without channel statistics.
- Designed a 4.7k-parameter neural demapper that fixed over-confident LLRs at 20–30 m/s (block errors 159 vs 176, p = 1.5e-5), and showed that a second DMRS symbol still beats 1-DMRS AI receivers at low SNR.

## One-line version

AI channel estimation and LLR generation for 5G NR PUSCH (Sionna, PyTorch): ~0.3 dB over LMMSE estimation, robustness gains at high speed, pilot-overhead trade-off analysis.

## How to talk about it

"My first version compared the CNN against LS and showed a big gain. When I added a proper LMMSE estimator, most of that gain went to LMMSE. The AI still adds about 0.3 dB, and the neural demapper helps at high speed, where LMMSE's error model breaks down. I report both versions in the repo."

Don't say the AI "beats the conventional receiver by 6 percentage points". That was against LS, which is the v1 result.

---

# Resume entry (v1, superseded: LS-only baseline)

This wording uses the successful 960-block-per-point CPU simulation. Keep the simulated scope and block count when discussing the result; do not describe estimator latency as end-to-end receiver latency.

**AI-Assisted 5G NR PUSCH Channel Estimation** | Python, PyTorch, NVIDIA Sionna

- Implemented a two-user 5G NR PUSCH link-level experiment with DMRS pilots, a 3GPP UMi channel, multi-antenna reception, and an LS channel-estimation plus LMMSE-detection baseline.
- Implemented a 56,962-parameter residual CNN that refines pilot-based LS channel estimates using the estimate and its error-variance map; trained and evaluated it on held-out 8–18 m/s mobility conditions.
- In a CPU simulation at 4 dB with 960 transport blocks per receiver, observed BLER of 2.08% (20/960; 95% Wilson CI 1.35–3.20%) for CNN-refined LS versus 8.85% (85/960; 7.22–10.82%) for LS; goodput was 1,323.8 versus 1,232.3 bits/slot/user. CNN channel-estimator latency was 13.18 ms p50 / 14.94 ms p95 on CPU.

These are Monte Carlo observations on a Sionna simulation, not an over-the-air result. The 0 dB comparison also had non-overlapping per-receiver Wilson intervals, but both receivers had high BLER. At 8–16 dB, intervals overlap; avoid generalizing the 4 dB comparison to every operating point.


## Updated entry with the neural demapper (use this one)

**AI-Assisted 5G NR PUSCH Receiver** | Python, PyTorch, NVIDIA Sionna

- Built a two-user 5G NR PUSCH link-level simulator (DMRS, 3GPP UMi channel, LMMSE detection, LDPC decoding) to benchmark AI receiver blocks against conventional ones on held-out 8–18 m/s mobility.
- Trained a 57k-parameter residual CNN to refine LS channel estimates; at 4 dB it reduced BLER from 8.85% to 2.08% (960 blocks each; 95% CIs 7.22–10.82% vs 1.35–3.20%).
- Designed a 4.7k-parameter neural demapper trained with BCE to produce calibrated LLRs; behind LS estimation it halved pooled 8–16 dB BLER (1.98% → 0.97%, 2,880 blocks, non-overlapping CIs) where max-log and APP demappers matched, and traced the gain to channel ageing via per-symbol bitwise mutual information.

Keep the scope when you discuss it: simulated four-PRB link, 960 blocks per point, CPU latency excludes decoding. The demapper gain was clear behind LS; behind the CNN estimator it was not statistically clear.
