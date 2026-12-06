"""
Histograms and scatter plots for the yeast histone-mark table (Weiner et al. 2015).

Input : Excel sheet or CSV file with 7 annotation columns (nuc_id, chr, center, coverage,
        gene, acc, gene_pos) followed by 26 marks x 6 time points.
        Row 1 = mark name, row 2 = time (0,4,8,15,30,60), data from row 3.
        'Input*' control columns are ignored.

Usage :
  python ptm_plots.py yeast_db.xlsx                       # all histograms
  python ptm_plots.py yeast_db.xlsx --scatter H3K4me3 H3K18ac --time 0
  python ptm_plots.py yeast_db.xlsx --change H3K18ac      # t=0 vs t=30
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANNOT = ["nuc_id", "chr", "center", "coverage", "gene", "acc", "gene_pos"]

def load(path, sheet=0):
    if str(path).lower().endswith((".csv", ".txt")):
        raw = pd.read_csv(path, header=None, low_memory=False)
    else:
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
    names, times = raw.iloc[0], raw.iloc[1]
    data = raw.iloc[2:].reset_index(drop=True)
    cols = []
    for i in range(raw.shape[1]):
        if i < len(ANNOT):
            cols.append((ANNOT[i], ""))
        else:
            cols.append((str(names[i]).strip(), int(float(times[i]))))
    data.columns = pd.MultiIndex.from_tuples(cols)
    # the file also holds 9 "Input*" control columns (not histone marks): skip them
    ptms = [p for p in dict.fromkeys(c[0] for c in cols[len(ANNOT):])
            if not p.lower().startswith("input")]
    times_ = sorted({c[1] for c in cols[len(ANNOT):]})
    for c in cols[len(ANNOT):]:
        data[c] = pd.to_numeric(data[c], errors="coerce")   # "NaN" text -> NaN
    return data, ptms, times_

def hist_per_time(data, ptm, times, outdir, bins=50):
    """One figure per PTM: a histogram for each time point, same bins and axes."""
    allv = np.concatenate([data[(ptm, t)].dropna().values for t in times])
    edges = np.linspace(allv.min(), allv.max(), bins + 1)      # SAME bins for all times
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, t in zip(axes.ravel(), times):
        ax.hist(data[(ptm, t)].dropna(), bins=edges, color="steelblue")
        ax.set_title(f"{ptm}  t = {t} min")
    fig.supxlabel("log2 (ChIP / input)")
    fig.supylabel("number of nucleosomes")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{ptm}_hist_by_time.png"), dpi=150)
    plt.close(fig)

def hist_all_times(data, ptm, times, outdir, bins=50):
    """One figure per PTM: all time points overlaid on the same axes.
    Different widths/styles are used so identical curves stay visible."""
    allv = np.concatenate([data[(ptm, t)].dropna().values for t in times])
    edges = np.linspace(allv.min(), allv.max(), bins + 1)
    cmap = plt.get_cmap("viridis")
    styles = ["-", "--", "-.", ":", "-", "--"]
    widths = [5.0, 4.0, 3.2, 2.5, 1.8, 1.0]       # early = thick, late = thin
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, t in enumerate(times):
        ax.hist(data[(ptm, t)].dropna(), bins=edges, histtype="step",
                lw=widths[k % 6], ls=styles[k % 6], alpha=0.9,
                color=cmap(k / (len(times) - 1)), label=f"{t} min")
    ax.set_xlabel("log2 (ChIP / input)"); ax.set_ylabel("number of nucleosomes")
    ax.set_title(f"{ptm}: all time points"); ax.legend(title="time")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{ptm}_hist_all_times.png"), dpi=150)
    plt.close(fig)
    # numbers: are the distributions really different?
    q = {t: data[(ptm, t)].dropna().describe(percentiles=[.05, .5, .95]) for t in times}
    print(f"\n{ptm}\n", pd.DataFrame(q).round(3).T[["mean", "std", "5%", "50%", "95%"]])

def hist_change(data, ptm, times, outdir, bins=80):
    """Per-nucleosome change relative to t=0, one outline per later time point."""
    t0 = times[0]
    cmap = plt.get_cmap("viridis")
    diffs = {t: (data[(ptm, t)] - data[(ptm, t0)]).dropna().values for t in times[1:]}
    lim = max(np.percentile(np.abs(v), 99.5) for v in diffs.values())
    edges = np.linspace(-lim, lim, bins + 1)
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, t in enumerate(times[1:], start=1):
        ax.hist(diffs[t], bins=edges, histtype="step", lw=1.8,
                color=cmap(k / (len(times) - 1)), label=f"{t} min")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"change vs t={t0}  (log2 units)"); ax.set_ylabel("number of nucleosomes")
    ax.set_title(f"{ptm}: change from t={t0}"); ax.legend(title="time")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{ptm}_hist_change.png"), dpi=150)
    plt.close(fig)

def scatter_pair(data, p1, p2, t, outdir):
    """Two different PTMs at one time point, one dot per nucleosome, coloured by density."""
    d = data[[(p1, t), (p2, t)]].dropna()
    x, y = d[(p1, t)].values, d[(p2, t)].values
    r = np.corrcoef(x, y)[0, 1]
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(x, y, gridsize=80, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, label="log10(nucleosomes per bin)")
    ax.set_xlabel(f"{p1} (t={t})"); ax.set_ylabel(f"{p2} (t={t})")
    ax.set_title(f"{p1} vs {p2}, t={t} min,  r = {r:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"scatter_{p1}_vs_{p2}_t{t}.png"), dpi=150)
    plt.close(fig)

def scatter_change(data, ptm, t0, t1, outdir):
    """Same PTM at two times: points off the diagonal changed during stress."""
    d = data[[(ptm, t0), (ptm, t1)]].dropna()
    x, y = d[(ptm, t0)].values, d[(ptm, t1)].values
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(x, y, gridsize=80, bins="log", cmap="viridis", mincnt=1)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lim, lim, "r--", lw=1)
    fig.colorbar(hb, label="log10(nucleosomes per bin)")
    ax.set_xlabel(f"{ptm} at t={t0}"); ax.set_ylabel(f"{ptm} at t={t1}")
    ax.set_title(f"{ptm}: t={t0} vs t={t1}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"scatter_{ptm}_t{t0}_vs_t{t1}.png"), dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", help="path to .xlsx or .csv"); ap.add_argument("--sheet", default=0)
    ap.add_argument("--out", default="plots"); ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--scatter", nargs=2, metavar=("PTM_X", "PTM_Y"))
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--change", metavar="PTM")
    ap.add_argument("--t1", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, ptms, times = load(a.xlsx, a.sheet)
    print(f"{len(data)} nucleosomes, {len(ptms)} PTMs, times {times}")
    if a.scatter:
        scatter_pair(data, *a.scatter, a.time, a.out)
    elif a.change:
        scatter_change(data, a.change, a.time, a.t1, a.out)
    else:
        for p in ptms:
            hist_per_time(data, p, times, a.out, a.bins)
            hist_all_times(data, p, times, a.out, a.bins)
            hist_change(data, p, times, a.out)
        print("saved", len(ptms) * 3, "figures to", a.out)
