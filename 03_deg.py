import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

os.makedirs("results/deg", exist_ok=True)
sc.settings.verbosity = 2

print("=" * 50)
print("  STEP 3 - DIFFERENTIAL EXPRESSION")
print("=" * 50)

print("\n[1/5] Loading clustered data...")
adata = sc.read_h5ad("data/clustered.h5ad")
print(f"  {adata.n_obs} cells x {adata.n_vars} genes")
print(f"  Clusters: {sorted(adata.obs['leiden'].unique().tolist())}")

# Use raw log-norm counts for DEG
adata_raw = adata.raw.to_adata()
adata_raw.obs["leiden"] = adata.obs["leiden"]

print("\n[2/5] Running Wilcoxon test (each cluster vs rest)...")
sc.tl.rank_genes_groups(adata_raw, groupby="leiden",
                        method="wilcoxon", key_added="rank_genes")
print("  Done")

print("\n[3/5] Extracting results...")
deg_df = sc.get.rank_genes_groups_df(adata_raw, group=None, key="rank_genes")
deg_df.columns = ["cluster", "gene", "score", "log2FC", "pval", "padj"]
deg_df["log2FC"] = deg_df["log2FC"].astype(float)
deg_df["padj"]   = deg_df["padj"].astype(float)
deg_df["-log10padj"] = -np.log10(deg_df["padj"].clip(lower=1e-300))

# Significant DEGs: padj < 0.05 and |log2FC| > 0.5
sig = deg_df[(deg_df["padj"] < 0.05) & (deg_df["log2FC"].abs() > 0.5)]
print(f"  Total DEGs (all clusters): {len(sig)}")
for cl in sorted(deg_df["cluster"].unique()):
    n = len(sig[sig["cluster"] == cl])
    print(f"    Cluster {cl}: {n} significant DEGs")

deg_df.to_csv("results/deg/all_deg_results.csv", index=False)
sig.to_csv("results/deg/significant_deg.csv", index=False)
print("  Saved: results/deg/all_deg_results.csv")
print("  Saved: results/deg/significant_deg.csv")

print("\n[4/5] Volcano plot (Cluster 1 - Monocytes vs rest)...")
cl1 = deg_df[deg_df["cluster"] == "1"].copy()

up   = (cl1["padj"] < 0.05) & (cl1["log2FC"] >  0.5)
down = (cl1["padj"] < 0.05) & (cl1["log2FC"] < -0.5)
ns   = ~(up | down)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(cl1.loc[ns,   "log2FC"], cl1.loc[ns,   "-log10padj"],
           s=6, c="#AAAAAA", alpha=0.4, label="Not significant")
ax.scatter(cl1.loc[up,   "log2FC"], cl1.loc[up,   "-log10padj"],
           s=10, c="#C44E52", alpha=0.8, label=f"Up ({up.sum()})")
ax.scatter(cl1.loc[down, "log2FC"], cl1.loc[down, "-log10padj"],
           s=10, c="#4C72B0", alpha=0.8, label=f"Down ({down.sum()})")

ax.axhline(-np.log10(0.05), ls="--", lw=1, color="grey")
ax.axvline( 0.5, ls="--", lw=1, color="grey")
ax.axvline(-0.5, ls="--", lw=1, color="grey")

# Label top 10 genes
top10 = cl1.nlargest(10, "-log10padj")
for _, r in top10.iterrows():
    ax.text(r["log2FC"], r["-log10padj"] + 1, r["gene"],
            fontsize=7, ha="center", fontweight="bold")

ax.set(title="Volcano Plot - Cluster 1 (Monocytes) vs Rest",
       xlabel="log2 Fold Change", ylabel="-log10(adjusted p-value)")
ax.legend()
plt.tight_layout()
plt.savefig("results/deg/volcano_cluster1.png", dpi=150)
plt.close()
print("  Saved: results/deg/volcano_cluster1.png")

print("\n[5/5] Heatmap of top 5 DEGs per cluster...")
top5 = (sig.groupby("cluster")
           .apply(lambda x: x.nlargest(5, "-log10padj"))
           .reset_index(drop=True))

top_genes = top5["gene"].unique().tolist()
valid_genes = [g for g in top_genes if g in adata_raw.var_names]

adata_sub = adata_raw[:, valid_genes]
expr = pd.DataFrame(
    adata_sub.X.toarray() if hasattr(adata_sub.X, "toarray") else adata_sub.X,
    index=adata_sub.obs["leiden"],
    columns=adata_sub.var_names
)
expr_mean = expr.groupby(level=0).mean().T

fig, ax = plt.subplots(figsize=(8, max(6, len(valid_genes) * 0.3)))
sns.heatmap(expr_mean, cmap="RdBu_r", center=0,
            linewidths=0.4, ax=ax,
            cbar_kws={"label": "Mean log-norm expression"})
ax.set(title="Top 5 DEGs per Cluster",
       xlabel="Cluster", ylabel="Gene")
plt.tight_layout()
plt.savefig("results/deg/heatmap_top_degs.png", dpi=150)
plt.close()
print("  Saved: results/deg/heatmap_top_degs.png")

print("\n" + "=" * 50)
print("  DEG ANALYSIS COMPLETE")
print("=" * 50)
print("  results/deg/volcano_cluster1.png")
print("  results/deg/heatmap_top_degs.png")
print("  results/deg/significant_deg.csv")
print("\n  Run 04_ml.py next!")