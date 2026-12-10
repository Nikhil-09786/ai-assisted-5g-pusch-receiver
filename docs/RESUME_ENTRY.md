# Resume entry

This version describes the implemented code and does not claim a measured performance gain. Add result numbers only after running the full notebook and checking `results/metrics.csv` and the plots.

**AI-Assisted 5G NR PUSCH Channel Estimation** | Python, PyTorch, NVIDIA Sionna

- Implemented a two-user 5G NR PUSCH link-level experiment with DMRS pilots, a 3GPP UMi channel, multi-antenna reception, and an LS channel-estimation plus LMMSE-detection baseline.
- Implemented a residual CNN that refines pilot-based channel estimates, with training and evaluation scripts for NMSE, BER, BLER, goodput, and estimator latency on held-out mobility conditions.

After running the experiment, replace the second bullet with a result-backed version if the data supports one. For example:

- Evaluated CNN-refined channel estimation against LS and perfect-CSI reference receivers on held-out [speed range] conditions; measured [NMSE/BLER/goodput result] at [Eb/N0] with [latency] estimator latency on [device].

Do not say the CNN improves BLER unless the saved results support that statement. If there is no reliable BLER gain, describe the measured trade-off instead.
