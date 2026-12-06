"""
Entropy of each histone mark at each time point (follows the meeting notes).

Steps, for every PTM and every time point:
  1. y = 2 ** value                      (undo the log2: value is log2(ChIP/input))
  2. histogram of y with 30 equal-width bins (same bin edges for all time points of that PTM)
  3. P_i = count_i / N                   (fraction of nucleosomes in bin i)
  4. H = sum_i P_i * log2(1 / P_i)       (entropy, in bits; empty bins contribute 0)
  5. H_norm = H / log2(30)               (0 = all in one bin, 1 = perfectly even)
  6. effective number of states = 2 ** H

Usage:  python entropy_ptm.py yeast_db.csv [--bins 30] [--out entropy_out]
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ptm_plots import load           # reuses the loader from ptm_plots.py

def entropy_from_counts(counts):
    p = counts / counts.sum()
    p = p[p > 0]                                  # 0 * log(1/0) is taken as 0
    return float(np.sum(p * np.log2(1.0 / p)))

def run(path, bins, out):
    os.makedirs(out, exist_ok=True)
    data, ptms, times = load(path)
    rows = []
    for ptm in ptms:
        y = {t: 2.0 ** data[(ptm, t)].dropna().values for t in times}      # step 1
        lo = min(v.min() for v in y.values()); hi = max(v.max() for v in y.values())
        edges = np.linspace(lo, hi, bins + 1)                               # same edges for all times
        for t in times:
            counts, _ = np.histogram(y[t], bins=edges)                       # step 2
            H = entropy_from_counts(counts)                                  # steps 3-4
            top = counts.max() / counts.sum()
            rows.append(dict(PTM=ptm, time=t, N=int(counts.sum()), H_bits=H,
                             H_normalized=H / np.log2(bins),                 # step 5
                             effective_states=2 ** H,                        # step 6
                             frac_in_fullest_bin=top))
        # histogram figure for this PTM: one panel per time point (x = bin number, y = frequency)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
        for ax, t in zip(axes.ravel(), times):
            ct, _ = np.histogram(y[t], bins=edges)
            Ht = entropy_from_counts(ct)
            ax.bar(np.arange(1, bins + 1), ct, width=0.85, color="steelblue")
            ax.set_title(f"t = {t} min   H = {Ht:.2f} bits")
        axes[0, 0].set_xticks(np.arange(1, bins + 1, 2 if bins <= 40 else max(1, bins // 20)))
        fig.supxlabel(f"bin number (1 to {bins}); equal-width slices of 2^value, {lo:.2f} to {hi:.1f}")
        fig.supylabel("frequency (number of nucleosomes)")
        fig.suptitle(f"{ptm}: histogram of 2^value in {bins} bins at each time point")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"{ptm}_hist_bins_all_times.png"), dpi=130); plt.close(fig)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "entropy_results.csv"), index=False)
    wide = res.pivot(index="PTM", columns="time", values="H_bits").round(4)
    wide.to_csv(os.path.join(out, "entropy_bits_table.csv"))
    # entropy vs time for all PTMs
    fig, ax = plt.subplots(figsize=(8, 5))
    for ptm in ptms:
        d = res[res.PTM == ptm]; ax.plot(d.time, d.H_bits, marker="o", ms=3, lw=1)
    ax.set_xlabel("time (min)"); ax.set_ylabel("entropy H (bits)")
    ax.set_title(f"Entropy of each PTM over time ({bins} bins on 2^value)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "entropy_vs_time.png"), dpi=150); plt.close(fig)
    return res, wide

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--bins", type=int, default=30)
    ap.add_argument("--out", default="entropy_out")
    a = ap.parse_args()
    res, wide = run(a.csv, a.bins, a.out)
    print(wide.to_string())
    print("\nSaved to", a.out)
