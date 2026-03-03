import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import os

os.makedirs("results/clustering", exist_ok=True)
sc.settings.verbosity = 2

print("=" * 50)
print("  STEP 2 - CLUSTERING")
print("=" * 50)

print("\n[1/5] Loading processed data...")
adata = sc.read_h5ad("data/processed.h5ad")
print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

print("\n[2/5] Running PCA...")
sc.tl.pca(adata, svd_solver="arpack", n_comps=50)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

var_ratio = adata.uns["pca"]["variance_ratio"]
axes[0].plot(range(1, 21), var_ratio[:20], "o-", color="#4C72B0", lw=2)
axes[0].set(title="Variance Explained per PC",
            xlabel="Principal Component", ylabel="Variance ratio")
axes[0].grid(alpha=0.3)

colors = {"0": "#4C72B0"}
pc_coords = adata.obsm["X_pca"]
axes[1].scatter(pc_coords[:, 0], pc_coords[:, 1],
                s=8, alpha=0.6, color="#4C72B0")
axes[1].set(title="PC1 vs PC2", xlabel="PC1", ylabel="PC2")

plt.tight_layout()
plt.savefig("results/clustering/pca.png", dpi=150)
plt.close()
print("  Saved: results/clustering/pca.png")

print("\n[3/5] Building neighbor graph + UMAP...")
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.umap(adata, min_dist=0.3)
print("  UMAP done")

print("\n[4/5] Leiden clustering...")
sc.tl.leiden(adata, resolution=0.5, key_added="leiden")
n_clusters = adata.obs["leiden"].nunique()
print(f"  Clusters found: {n_clusters}")

fig, ax = plt.subplots(figsize=(8, 6))
sc.pl.umap(adata, color="leiden", ax=ax, show=False,
           title=f"UMAP - Leiden Clusters (n={n_clusters})",
           frameon=False)
plt.tight_layout()
plt.savefig("results/clustering/umap_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: results/clustering/umap_clusters.png")

print("\n[5/5] Finding marker genes per cluster...")
sc.tl.rank_genes_groups(adata, groupby="leiden",
                        method="wilcoxon", key_added="rank_genes")

markers = sc.get.rank_genes_groups_df(adata, group=None, key="rank_genes")
top3 = (markers.groupby("group")
               .apply(lambda x: x.nlargest(3, "scores"))
               .reset_index(drop=True))

print("\n  Top 3 marker genes per cluster:")
print(top3[["group", "names", "scores", "pvals_adj"]].to_string(index=False))

top3.to_csv("results/clustering/top_markers.csv", index=False)
print("\n  Saved: results/clustering/top_markers.csv")

adata.write("data/clustered.h5ad")
print("  Saved: data/clustered.h5ad")

print("\n" + "=" * 50)
print("  CLUSTERING COMPLETE")
print("=" * 50)
print(f"  Clusters : {n_clusters}")
print(f"  UMAP     : results/clustering/umap_clusters.png")
print(f"  Markers  : results/clustering/top_markers.csv")
print("\n  Run 03_deg.py next!")