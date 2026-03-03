# Single-Cell RNA-seq Analysis of Human Immune Cells
### Transcriptomic profiling of PBMC 3k using unsupervised clustering and ML classification

---

I built this project to learn how gene expression data can reveal the identity 
of individual cells — without any prior labels. Starting from raw count data, 
the pipeline walks through every stage of a real scRNA-seq workflow: cleaning 
the data, finding structure in it, understanding what makes each cell population 
distinct, and finally asking whether a machine learning model can learn those 
distinctions automatically.

The dataset is the PBMC 3k (Peripheral Blood Mononuclear Cells) from 10x 
Genomics — a standard benchmark in the field, containing 2,700 blood immune 
cells from a healthy human donor.

---

## What the pipeline does

The analysis runs in five stages, each building on the previous:

**1. Quality Control & Preprocessing**  
Raw sequencing data is messy. Cells with too few detected genes are likely 
empty droplets. Cells with too many are likely doublets (two cells captured 
as one). Cells with high mitochondrial gene content are usually dying. This 
step filters all of those out, leaving 2,638 high-quality cells. Counts are 
then normalized across cells and log-transformed to stabilize variance. From 
the remaining 13,673 expressed genes, the 1,830 most variable ones are 
selected — these carry the most biological signal.

**2. Dimensionality Reduction & Clustering**  
1,830 genes is still a lot of dimensions to reason about. PCA reduces this to 
50 principal components, capturing the major axes of variation. A k-nearest 
neighbor graph is built on these components, and UMAP projects everything into 
2D for visualization. Leiden community detection then finds 5 natural clusters 
in the data — with no knowledge of what cell types should exist.

**3. Marker Gene Discovery**  
Each cluster is compared against all others using the Wilcoxon rank-sum test. 
The genes that are significantly more active in one cluster tell you what that 
cluster actually is. LYZ and S100A9 point to monocytes. NKG7 and GZMA point 
to cytotoxic cells. CD79A points to B cells. The clusters map cleanly onto 
known immune cell types.

**4. Differential Expression Analysis**  
A formal statistical test (Wilcoxon, Benjamini-Hochberg corrected) identifies 
3,819 significant DEGs across all clusters. Volcano plots show the magnitude 
and significance of expression changes. A heatmap of the top genes per cluster 
makes the cell-type signatures visually clear.

**5. ML Classification**  
Finally, Random Forest and SVM classifiers are trained on the top 50 PCA 
components to predict cell type labels. Both models hit ~99.9% AUC with 97% 
accuracy under 5-fold cross-validation — showing that the transcriptional 
differences between these populations are strong enough for a model to learn 
reliably.

---

## Results

| Cell Type | Cluster | Top Marker Genes |
|-----------|---------|-----------------|
| CD4+ T Cells | 0 | LDHB, RPS12, IL7R |
| CD14+ Monocytes | 1 | LYZ, S100A9, CST3 |
| CD8+ / NK Cells | 2 | NKG7, CST7, GZMA |
| B Cells | 3 | CD79A, CD74, HLA-DRA |
| Monocyte Subset | 4 | SAT1, COTL1, LST1 |

| Model | AUC | Accuracy |
|-------|-----|----------|
| Random Forest | 0.9986 | 97.1% |
| SVM (RBF) | 0.9994 | 97.4% |

Total significant DEGs found: **3,819** (padj < 0.05, |log2FC| > 0.5)

---

## Figures

**UMAP — Cell Type Identity**
![UMAP](results/figures/fig1_umap_named.png)

**DEG Heatmap — Top 6 genes per cell type**
![Heatmap](results/figures/fig2_heatmap_degs.png)

**Dot Plot — Marker gene expression and detection rate**
![Dotplot](results/figures/fig3_dotplot.png)

**ML Dashboard — CV performance, confusion matrix, gene importance**
![ML](results/figures/fig4_ml_dashboard.png)

---

## How to run it
```bash
# Clone and enter the project
git clone https://github.com/yourusername/scrna_project
cd scrna_project

# Install dependencies
pip install scanpy leidenalg python-igraph scikit-learn \
            matplotlib seaborn pandas numpy anndata

# Run the pipeline end to end
python3 00_download.py      # download PBMC 3k (~22MB)
python3 01_preprocess.py    # QC, normalize, select HVGs
python3 02_clustering.py    # PCA, UMAP, Leiden clustering
python3 03_deg.py           # differential expression
python3 04_ml.py            # Random Forest + SVM
python3 05_visualize.py     # generate all figures
```

No GPU required. Runs fully on CPU. Total runtime around 10–15 minutes.

---

## Project structure
```
scrna_project/
├── 00_download.py          dataset download
├── 01_preprocess.py        QC, normalization, HVG selection
├── 02_clustering.py        PCA, UMAP, Leiden, marker genes
├── 03_deg.py               differential expression + volcano
├── 04_ml.py                Random Forest + SVM classification
├── 05_visualize.py         publication-quality figures
├── data/
│   ├── raw/                original downloaded data
│   ├── processed.h5ad      after QC and normalization
│   └── clustered.h5ad      after clustering
└── results/
    ├── qc/                 QC distribution plots
    ├── clustering/         UMAP, PCA, marker CSVs
    ├── deg/                volcano plots, DEG tables
    ├── ml/                 model outputs, gene importance
    └── figures/            final presentation figures
```

---

## Stack

Python 3.10 · Scanpy 1.11 · AnnData · UMAP · Leiden (leidenalg) ·  
scikit-learn · seaborn · matplotlib · pandas · numpy

---

## What I learned

Going into this I understood the concept of gene expression but had never 
worked with single-cell data. A few things surprised me:

- How well unsupervised clustering recovers known biology. The algorithm had 
  no idea what a monocyte was — it just found that certain cells consistently 
  co-express LYZ, S100A9, and CST3, and grouped them together. That group 
  turned out to be exactly what immunologists call a monocyte.

- How strong the transcriptional signal is. An AUC of 0.999 sounds too good, 
  but it reflects the fact that different immune cell types really do have 
  dramatically different gene expression programs. The biology is doing most 
  of the work.

- The importance of the preprocessing decisions. Changing the mitochondrial 
  threshold or the HVG count noticeably affects downstream clustering. There 
  is more judgment involved than I expected.