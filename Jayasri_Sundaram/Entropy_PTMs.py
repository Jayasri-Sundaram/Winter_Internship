import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 2^(normalised signal values)
df=pd.read_csv("yeast_data.csv")
ptms = ["H2AK5ac", "H2AS129ph", "H3K14ac", "H3K18ac", "H3K23ac", "H3K27ac","H3K36me", "H3K36me2", "H3K36me3", "H3K4ac", "H3K4me", "H3K4me2","H3K4me3", "H3K56ac", "H3K79me", "H3K79me3", "H3K9ac", "H3S10ph","H4K12ac", "H4K16ac", "H4K20me", "H4K5ac", "H4K8ac", "H4R3me","H4R3me2s", "Htz1"]
times = ["0 mins", "4 mins", "8 mins", "15 mins", "30 mins", "60 mins"]
new_df=2**df
new_df.columns=[f"{ptm} ({time})"for ptm in ptms for time in times]
new_df.to_csv("yeast_data_updated.csv",index=False)

#plotting histogram for every column and extracting the entropy value into another file.
df=pd.read_csv("yeast_data_updated.csv")
entropy_results = []
for ptm in ptms:
    columns=[f"{ptm} ({time})" for time in times]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"Histogram of Histone Modification Signal Distribution Across Time Points-{ptm}", fontsize=16)
    axes=axes.flatten()
    for i, column_name in enumerate(columns):
        value=df[column_name].dropna().to_numpy() #to remove NA values and convert the values to numpy array
        minimum=value.min()
        maximum=value.max()
        #bin_width=(maximum-minimum)/30 #bin_size=30
        boundaries=np.linspace(minimum,maximum,31) # [low,high) except for the last bin (includes the max value)
        frequencies,edges=np.histogram(value,bins=boundaries)
        n=len(value)
        probabilities=frequencies/n
        nonzero_probabilities=probabilities[probabilities>0]
        entropy=-np.sum(nonzero_probabilities*np.log2(nonzero_probabilities))
        entropy_results.append({"Column":column_name,"Entropy (bits)":entropy})
        axes[i].hist(value,bins=boundaries,edgecolor="black")
        axes[i].set_title(f"{ptm} ({times[i]})",fontsize=10)
    fig.supxlabel("Signal intensity",fontsize=10)
    fig.supylabel("Frequency",fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{ptm}_histograms.png",dpi=300,bbox_inches="tight")
    #plt.show()
entropy_df = pd.DataFrame(entropy_results)
entropy_df.to_csv("yeast_entropy.csv",index=False)

#barplot--Shannon entropy for 26 PTMs across all the time points (t=0,4,8,15,30,60 minutes)
df_entropy=pd.read_csv("yeast_entropy.csv")
fig, axes = plt.subplots(2, 3, figsize=(13, 8),sharex=True, sharey=True)
axes=axes.flatten()
for i,time in enumerate(times):
    df_time = df_entropy.assign(PTM=df_entropy["Column"].str.extract(rf"^(.*?)\s*\({time}\)$")).dropna(subset=["PTM"]) #extracting the columns with time
    axes[i].bar(df_time["PTM"],df_time["Entropy (bits)"],edgecolor="black")
    axes[i].set_title(f"Shannon Entropy at {time}",fontsize=10)
    axes[i].tick_params(axis="x", rotation=90)
fig.supxlabel("Histone Post-Translational Modifications (PTMs)",fontsize=10)
fig.supylabel("Shannon Entropy (bits)",fontsize=10)
fig.suptitle("Shannon Entropy of 26 Histone PTMs Across Time Points", fontsize=13)
plt.tight_layout()
plt.savefig("Shannon_Entropy_PTMs.png", dpi=300, bbox_inches="tight")
#plt.show()
