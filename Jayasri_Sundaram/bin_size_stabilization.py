import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("yeast_data_updated.csv")
min_bins =10
max_bins =5000
step = 1
bin_sizes = range(min_bins, max_bins + 1, step)
entropy_results = []
stabilisation_results = []
df_0mins = df[[column for column in df.columns if column.endswith("(0 mins)")]]
for column in df_0mins.columns:
    value = df_0mins[column].dropna().to_numpy()
    minimum = value.min()
    maximum = value.max()
    for bin_size in bin_sizes:
        boundaries = np.linspace(minimum, maximum, bin_size + 1)
        frequencies, edges = np.histogram(value, bins=boundaries)
        n = len(value)
        probabilities = frequencies / n
        nonzero_probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(nonzero_probabilities * np.log2(nonzero_probabilities))
        entropy_results.append({"Column": column,"Bin Size": bin_size,"Entropy (bits)": entropy})
entropy_df = pd.DataFrame(entropy_results)
entropy_df.to_csv("yeast_entropy_binsize.csv",index=False)

tolerance = 0.001
window_size = 50
consecutive_windows = 3
for column in df_0mins.columns:
    subset = entropy_df[entropy_df["Column"] == column]
    entropy = subset["Entropy (bits)"].to_numpy()
    bins = subset["Bin Size"].to_numpy()
    stable_bin = None
    stable_entropy = None
    total_window_size = window_size * consecutive_windows
    for i in range(len(entropy) - total_window_size + 1):
        stable = True
        for j in range(consecutive_windows):
            start = i + j * window_size
            end = start + window_size
            window_entropy = entropy[start:end]
            mean_entropy = np.mean(np.abs(window_entropy))
            if mean_entropy < 1e-12:
                variation = (np.max(window_entropy) -np.min(window_entropy))
            else:
                variation = (np.max(window_entropy) -np.min(window_entropy)) / mean_entropy
            if variation >= tolerance:
                stable = False
                break
        if stable:
            stable_bin = bins[i]
            stable_entropy = entropy[i]
            break
    if stable_bin is not None:
        status = "Stabilized"
    else:
        status = "Not Stabilized"
    stabilisation_results.append({"Column": column,"Stabilization Bin Count":stable_bin if stable_bin is not None else "NA","Stabilization Entropy":stable_entropy if stable_entropy is not None else "NA","Status": status})

    plt.figure(figsize=(10, 5))
    plt.plot(bins,entropy,linewidth=1.2)
    if stable_bin is not None:
        plt.scatter(stable_bin,stable_entropy,color="red",s=60,zorder=5)
        plt.axvline(x=stable_bin,color="red",linestyle=":",linewidth=1.5)
        plt.axhline(y=stable_entropy,color="red",linestyle=":",linewidth=1.5)
        plt.annotate(f"({stable_bin}, {stable_entropy:.4f})",(stable_bin, stable_entropy),xytext=(5,5),textcoords="offset points",fontsize=8)
    plt.xlabel("Bin Size",fontsize=9)
    plt.ylabel("Shannon Entropy (bits)",fontsize=9)
    plt.title(f"Entropy vs Bin Size: {column}",fontsize=10)
    plt.tight_layout()
    plt.savefig(f"entropy_stabilization_{column}.png",dpi=300)
    #plt.show()
    #plt.close()
stability_df = pd.DataFrame(stabilisation_results)
stability_df.to_csv("entropy_stabilization_points.csv",index=False)


