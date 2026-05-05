# SOLUTION.md

## Reproducibility instructions

Requirements: Python 3, numpy, scipy, gdown.

```
pip install numpy scipy gdown
python applicant_solution.py
```

I used scipy==1.17.1, numpy==2.4.4, gdown==6.0.0

**IMPORTANT**: `fuzzy` is deprecated in gdown>=6 (or even earlier versions). If you have an older version, pass this option when calling `gdown.download()`. Otherwise, remove it. In the current version I left it as-is, copying the download code from the original script.

The script downloads `challenge.mat` automatically on first run, runs baseline and solution, and writes `results.json`.

## Final solution description

### Approach

**Stage 1 — TX cancellation.**
This is the baseline. It builds nonlinear combinations of TX channels (third-order cross-products), fits a linear model on a windowed segment of the signal, and subtracts the predicted TX interference from `rx`. The result is `rx1 = rx - tx_pred`.

**Stage 2 — Rank-1 cancellation.**
The external source appears in all 4 RX channels simultaneously, with different amplitude and phase per channel. Mathematically this means the external interference is rank-1 in the spatial domain. To estimate it, I filter `rx1` to the interference band, compute the spatial covariance matrix, and take its dominant eigenvector. The rank-1 component is then the projection of the signal onto that eigenvector.

I run this estimation twice. The first pass gives `r1` and removes most of the external interference. What remains in `rx2 = rx1 - r1` is cleaner, so the second pass gives a better estimate `r1b`. Both are subtracted from `rx` in one step:

```
rx_hat = rx - tx_pred - r1 - r1b
```

Doing it in one step matters. The scorer checks that the removed component `rx - rx_hat` can be explained as TX-driven plus rank-1. If we subtract things gradually across multiple steps, the accumulated result no longer fits that decomposition and the score is forced to 0.

### What contributed most

Adding the first rank-1 pass already moved the score from 4 dB to 7 dB. The second pass added another 2 dB on top of that, bringing it to ~9 dB. The reason the second pass helps is that the first pass leaves a small coherent residue — the eigenvector estimate is slightly off because the TX interference was not perfectly removed before. Once the first pass cleans up the dominant external component, the second estimate is more accurate.

### Results

```json
{
  "baseline": {
    "per_channel_db": [
      3.9773294290777956,
      4.863418319586817,
      3.485512067382908,
      3.7449751197082164
    ],
    "average_db": 4.017808733938934
  },
  "yours": {
    "per_channel_db": [
      8.867961681520493,
      10.267487624735045,
      8.975289638581348,
      7.747445905939858
    ],
    "average_db": 8.964546212694186
  }
}
```

## Experiments and failed attempts

**Iterative TX + rank-1 loop.**
I tried looping `fit(sig) -> rank1(sig)` and updating `sig` each iteration. The score came out 0 dB (INVALID). The problem is that the scorer decomposes the total removed component `rx - rx_hat` and checks that it fits the TX + rank-1 model with at least 0.95 explainability. When you accumulate corrections across iterations, the sum no longer satisfies that constraint.

**Re-fitting TX on a cleaner signal.**
I tried first removing a rough rank-1 estimate, then re-fitting the TX model on the result, then subtracting both. This gave explainability 0.944, just below the 0.95 threshold. The re-fitted TX prediction drifts slightly from the original model basis, which makes the removed component partially unexplainable.

**More than two rank-1 passes.**
Three or more passes also gave INVALID results, with explainability dropping to 0.90. Two passes are close to the limit already — the third one pushes the unexplained-to-residual ratio above 0.80.