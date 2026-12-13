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

Replace the last sentence with your measured conditions and results after running the notebook.

