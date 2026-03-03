import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("results/qc", exist_ok=True)
sc.settings.verbosity = 2

print("=" * 50)
print("  STEP 1 - PREPROCESSING & QC")
print("=" * 50)

print("\n[1/6] Loading raw data...")
adata = sc.read_h5ad("data/raw/pbmc3k_raw.h5ad")
print(f"  Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

print("\n[2/6] Computing QC metrics...")
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
print(f"  Mitochondrial genes found: {adata.var['mt'].sum()}")
print(f"  Median genes/cell: {adata.obs['n_genes_by_counts'].median():.0f}")
print(f"  Median counts/cell: {adata.obs['total_counts'].median():.0f}")

print("\n[3/6] Plotting QC metrics...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(adata.obs["n_genes_by_counts"], bins=60, color="#4C72B0", edgecolor="white")
axes[0].set(title="Genes per Cell", xlabel="# genes", ylabel="# cells")
axes[0].axvline(200,  color="red",    ls="--", lw=1.5, label="min=200")
axes[0].axvline(2500, color="orange", ls="--", lw=1.5, label="max=2500")
axes[0].legend(fontsize=8)

axes[1].hist(adata.obs["total_counts"], bins=60, color="#55A868", edgecolor="white")
axes[1].set(title="Total Counts per Cell", xlabel="total counts")

axes[2].hist(adata.obs["pct_counts_mt"], bins=60, color="#C44E52", edgecolor="white")
axes[2].set(title="% Mitochondrial Counts", xlabel="% mito")
axes[2].axvline(5, color="red", ls="--", lw=1.5, label="max=5%")
axes[2].legend(fontsize=8)

plt.suptitle("PBMC 3k - Quality Control", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/qc/qc_before_filter.png", dpi=150)
plt.close()
print("  Saved: results/qc/qc_before_filter.png")

print("\n[4/6] Filtering low-quality cells...")
before = adata.n_obs
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_cells(adata, max_genes=2500)
sc.pp.filter_genes(adata, min_cells=3)
adata = adata[adata.obs["pct_counts_mt"] < 5].copy()
print(f"  Before : {before} cells")
print(f"  After  : {adata.n_obs} cells  ({before - adata.n_obs} removed)")
print(f"  Genes  : {adata.n_vars}")

print("\n[5/6] Normalizing and log-transforming...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata

print("\n[6/6] Finding highly variable genes...")
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
n_hvg = adata.var["highly_variable"].sum()
print(f"  HVGs selected: {n_hvg}")

plt.figure(figsize=(8, 4))
sc.pl.highly_variable_genes(adata, show=False)
plt.tight_layout()
plt.savefig("results/qc/highly_variable_genes.png", dpi=150)
plt.close()
print("  Saved: results/qc/highly_variable_genes.png")

adata = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(adata, max_value=10)
adata.write("data/processed.h5ad")

print("\n" + "=" * 50)
print("  PREPROCESSING COMPLETE")
print("=" * 50)
print(f"  Final : {adata.n_obs} cells x {adata.n_vars} genes")
print("  Saved : data/processed.h5ad")
print("  Run 02_clustering.py next!")