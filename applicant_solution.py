import json
import gdown
import numpy as np
from scipy.io import loadmat
from task_and_baseline import baseline, build_task_helpers

url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"
gdown.download(url, downloaded_file, quiet=False, fuzzy=True)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def _rank1_component(sig, sf):
    band = np.column_stack([sf(sig[:, c]) for c in range(sig.shape[1])])
    cov = band.conj().T @ band / band.shape[0]
    _, vecs = np.linalg.eigh(cov)
    shared = band @ vecs[:, -1]
    denom = np.vdot(shared, shared) + 1e-30
    coeffs = np.array([np.vdot(shared, band[:, c]) / denom for c in range(sig.shape[1])])
    return np.outer(shared, coeffs)


def your_canceller(tx_n, rx):
    """Release placeholder: applicants should replace this with their own method."""
    fit = helpers["fit_tx_prediction"]
    sf = helpers["score_filter"]
    tx_pred = fit(rx)
    rx1 = rx - tx_pred
    r1 = _rank1_component(rx1, sf)
    rx2 = rx1 - r1
    r1b = _rank1_component(rx2, sf)
    return rx - tx_pred - r1 - r1b


print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)