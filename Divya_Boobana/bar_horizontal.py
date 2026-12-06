"""Horizontal bar plots: y-axis = the 26 PTMs, x-axis = entropy (bits), for chosen time points.
Makes one image per time point and one side-by-side image with all chosen times (shared x-axis).

Usage: python bar_horizontal.py entropy_out/entropy_results.csv                 # t = 0 and 4
       python bar_horizontal.py entropy_out/entropy_results.csv --times 0 4 30  # any times
       add --sort to sort the bars by the entropy at the first time point"""
import argparse, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--out", default="bar_horizontal_out")
ap.add_argument("--times", type=int, nargs="+", default=[0, 4])
ap.add_argument("--sort", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

res = pd.read_csv(a.csv)
order = list(dict.fromkeys(res.PTM))                       # order of the data file
first = res[res.time == a.times[0]].set_index("PTM").H_bits
if a.sort:
    order = list(first.loc[order].sort_values().index)
xmax = res[res.time.isin(a.times)].H_bits.max() * 1.12

def draw(ax, t, show_ylabel=True):
    d = res[res.time == t].set_index("PTM").H_bits.loc[order]
    ax.barh(order, d.values, color="steelblue")
    for i, v in enumerate(d.values):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, xmax); ax.set_xlabel("entropy H (bits)")
    if show_ylabel: ax.set_ylabel("PTM")
    ax.set_title(f"t = {t} min")

# one figure per time point
for t in a.times:
    fig, ax = plt.subplots(figsize=(8, 9))
    draw(ax, t)
    ax.invert_yaxis()                       # first PTM at the top
    ax.set_title(f"Entropy of each PTM at t = {t} min (30 bins on 2^value)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"bar_horizontal_t{t}.png"), dpi=150); plt.close(fig)

# side-by-side
fig, axes = plt.subplots(1, len(a.times), figsize=(7 * len(a.times), 9), sharey=True, sharex=True)
axes = [axes] if len(a.times) == 1 else list(axes)
for k, (ax, t) in enumerate(zip(axes, a.times)):
    draw(ax, t, show_ylabel=(k == 0))
axes[0].invert_yaxis()                       # shared y-axis: flip once only
fig.suptitle("Entropy of each PTM (30 bins on 2^value)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "bar_horizontal_side_by_side.png"), dpi=150); plt.close(fig)
print("saved", sorted(os.listdir(a.out)))
