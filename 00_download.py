import scanpy as sc
import os

os.makedirs("data/raw", exist_ok=True)

print("Downloading PBMC 3k dataset (~22MB)...")
adata = sc.datasets.pbmc3k()

print(f"Cells : {adata.n_obs}")
print(f"Genes : {adata.n_vars}")

adata.write("data/raw/pbmc3k_raw.h5ad")
print("Saved : data/raw/pbmc3k_raw.h5ad")
print("DONE!")
