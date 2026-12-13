# Resume entry

This version describes the implemented code and does not claim a measured performance gain. Replace it with the result-backed version only after a successful full evaluation and review of `results/metrics.csv`, `run_metadata.json`, and the plots.

**AI-Assisted 5G NR PUSCH Channel Estimation** | Python, PyTorch, NVIDIA Sionna

- Implemented a two-user 5G NR PUSCH link-level experiment with DMRS pilots, a 3GPP UMi channel, multi-antenna reception, and an LS channel-estimation plus LMMSE-detection baseline.
- Implemented a residual CNN that uses LS channel estimates and pilot error variance to predict a complex channel correction; built seeded training and evaluation workflows for NMSE, BER, BLER, goodput, and estimator latency under a held-out mobility shift.

After running and reviewing the experiment, add a third bullet only if the data supports it. State the simulated scope and denominator explicitly. For example:

- Evaluated CNN-refined channel estimation against LS and perfect-CSI reference receivers on held-out [speed range] conditions; measured [NMSE/BLER/goodput result] at [Eb/N0] with [latency] estimator latency on [device].

Do not say the CNN improves BLER unless the saved results support that statement. If there is no reliable BLER gain, describe the measured trade-off instead.

