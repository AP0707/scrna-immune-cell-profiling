import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA as skPCA
from matplotlib.patches import Patch
import os

os.makedirs("results/figures", exist_ok=True)
sc.settings.verbosity = 0

# ── Dark style ────────────────────────────────────────────────
plt.style.use("dark_background")
plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "font.size"        : 11,
    "axes.titlesize"   : 13,
    "axes.titleweight" : "bold",
    "axes.facecolor"   : "#1a1a2e",
    "figure.facecolor" : "#0f0f1a",
    "axes.edgecolor"   : "#444466",
    "grid.color"       : "#333355",
    "text.color"       : "#e0e0ff",
    "axes.labelcolor"  : "#e0e0ff",
    "xtick.color"      : "#aaaacc",
    "ytick.color"      : "#aaaacc",
})

CELL_TYPES = {
    "0": "CD4+ T Cells",
    "1": "CD14+ Monocytes",
    "2": "CD8+/NK Cells",
    "3": "B Cells",
    "4": "Monocyte Subset",
}

PALETTE = {
    "CD4+ T Cells"    : "#00b4d8",
    "CD14+ Monocytes" : "#ef476f",
    "CD8+/NK Cells"   : "#06d6a0",
    "B Cells"         : "#ffd166",
    "Monocyte Subset" : "#c77dff",
}

MARKERS = {
    "CD4+ T Cells"    : ["LDHB",  "RPS12", "IL7R"],
    "CD14+ Monocytes" : ["LYZ",   "S100A9","CST3"],
    "CD8+/NK Cells"   : ["NKG7",  "CST7",  "GZMA"],
    "B Cells"         : ["CD79A", "CD74",  "HLA-DRA"],
    "Monocyte Subset" : ["SAT1",  "COTL1", "LST1"],
}

cell_order = list(PALETTE.keys())

print("=" * 55)
print("  STEP 5 - VISUALIZATIONS (Dark Style)")
print("=" * 55)

print("\nLoading data...")
adata     = sc.read_h5ad("data/clustered.h5ad")
adata.obs["cell_type"] = adata.obs["leiden"].map(CELL_TYPES)
adata_raw = adata.raw.to_adata()
adata_raw.obs["cell_type"] = adata.obs["cell_type"]
adata_raw.obs["leiden"]    = adata.obs["leiden"]
print(f"  {adata.n_obs} cells x {adata.n_vars} genes")


# ══════════════════════════════════════════════════════
# FIGURE 1 — UMAP with cell type names
# ══════════════════════════════════════════════════════
print("\n[1/4] UMAP with cell type names...")

fig, axes = plt.subplots(1, 2, figsize=(18, 7),
                         facecolor="#0f0f1a")
fig.patch.set_facecolor("#0f0f1a")

for ax in axes:
    ax.set_facecolor("#1a1a2e")

# Left panel — scatter by cell type
for ct, color in PALETTE.items():
    mask = adata.obs["cell_type"] == ct
    axes[0].scatter(
        adata.obsm["X_umap"][mask, 0],
        adata.obsm["X_umap"][mask, 1],
        c=color, label=ct, s=14, alpha=0.85,
        edgecolors="none"
    )
axes[0].set(title="Cell Type Identity", xlabel="UMAP 1", ylabel="UMAP 2")
axes[0].set_xticks([]); axes[0].set_yticks([])
leg = axes[0].legend(
    title="Cell Type", bbox_to_anchor=(0.01, 0.99),
    loc="upper left", fontsize=9, markerscale=2,
    framealpha=0.2, edgecolor="#444466",
    labelcolor="#e0e0ff", title_fontsize=10
)
leg.get_title().set_color("#e0e0ff")

# Right panel — centroid labels
for ct, color in PALETTE.items():
    mask   = adata.obs["cell_type"] == ct
    coords = adata.obsm["X_umap"][mask]
    axes[1].scatter(coords[:, 0], coords[:, 1],
                    c=color, s=14, alpha=0.85, edgecolors="none")
    cx, cy = coords.mean(axis=0)
    axes[1].text(
        cx, cy, ct,
        fontsize=8.5, fontweight="bold",
        ha="center", color="white",
        bbox=dict(boxstyle="round,pad=0.3",
                  fc=PALETTE[ct], alpha=0.75, ec="none")
    )
axes[1].set(title="Labeled Centroids", xlabel="UMAP 1", ylabel="UMAP 2")
axes[1].set_xticks([]); axes[1].set_yticks([])

plt.suptitle("PBMC 3k — Immune Cell Type Discovery (Leiden Clustering)",
             fontsize=15, fontweight="bold", color="#e0e0ff", y=1.01)
plt.tight_layout()
plt.savefig("results/figures/fig1_umap_named.png",
            dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("  Saved: results/figures/fig1_umap_named.png")


# ══════════════════════════════════════════════════════
# FIGURE 2 — Heatmap: top DEGs per cluster
# ══════════════════════════════════════════════════════
print("\n[2/4] DEG heatmap...")

deg_df = pd.read_csv("results/deg/significant_deg.csv")
deg_df["cluster"] = deg_df["cluster"].astype(str)

top6 = (deg_df.groupby("cluster")
              .apply(lambda x: x.nlargest(6, "-log10padj"),
                     include_groups=False)
              .reset_index(level=0)
              .reset_index(drop=True))
top6["cluster"] = top6["cluster"].astype(str)

plot_genes = top6["gene"].unique().tolist()
valid_genes = [g for g in plot_genes if g in adata_raw.var_names]

# Build mean expression matrix: genes x cell_types
expr_matrix = pd.DataFrame(index=valid_genes, columns=cell_order)
for ct in cell_order:
    mask = adata_raw.obs["cell_type"] == ct
    sub  = adata_raw[mask][:, valid_genes]
    vals = sub.X.toarray() if hasattr(sub.X, "toarray") else sub.X
    expr_matrix[ct] = vals.mean(axis=0)
expr_matrix = expr_matrix.astype(float)

# Row-normalize (z-score per gene)
expr_z = expr_matrix.subtract(expr_matrix.mean(axis=1), axis=0)
expr_z = expr_z.divide(expr_matrix.std(axis=1).replace(0, 1), axis=0)

# Cluster label colors for row annotation
cluster_of_gene = {}
for _, row in top6.iterrows():
    if row["gene"] in valid_genes:
        cluster_of_gene[row["gene"]] = row["cluster"]

row_colors = [PALETTE[CELL_TYPES[cluster_of_gene.get(g, "0")]]
              for g in valid_genes]

fig, ax = plt.subplots(figsize=(10, max(8, len(valid_genes) * 0.38)),
                       facecolor="#0f0f1a")
ax.set_facecolor("#0f0f1a")

sns.heatmap(
    expr_z,
    cmap="coolwarm",
    center=0,
    ax=ax,
    linewidths=0.4,
    linecolor="#0f0f1a",
    xticklabels=[c.replace(" ", "\n") for c in cell_order],
    yticklabels=valid_genes,
    cbar_kws={"label": "Z-score expression", "shrink": 0.6},
)

# Color the y tick labels by cell type
for ytick, gene in zip(ax.get_yticklabels(), valid_genes):
    cl  = cluster_of_gene.get(gene, "0")
    ytick.set_color(PALETTE[CELL_TYPES[cl]])
    ytick.set_fontsize(8)

ax.set_xticklabels(ax.get_xticklabels(),
                   color="#e0e0ff", fontsize=10, rotation=30, ha="right")
ax.set(title="Top 6 Differentially Expressed Genes per Cell Type",
       ylabel="Gene", xlabel="Cell Type")
ax.title.set_color("#e0e0ff")
ax.yaxis.label.set_color("#e0e0ff")
ax.xaxis.label.set_color("#e0e0ff")

# Colorbar styling
cbar = ax.collections[0].colorbar
cbar.ax.yaxis.set_tick_params(color="#aaaacc")
cbar.ax.yaxis.label.set_color("#e0e0ff")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaacc")

# Legend: gene color = cell type
legend_els = [Patch(facecolor=PALETTE[ct], label=ct)
              for ct in cell_order]
ax.legend(handles=legend_els, title="Gene belongs to",
          bbox_to_anchor=(1.18, 1), loc="upper left",
          fontsize=8, title_fontsize=9,
          framealpha=0.2, edgecolor="#444466",
          labelcolor="#e0e0ff")

plt.tight_layout()
plt.savefig("results/figures/fig2_heatmap_degs.png",
            dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("  Saved: results/figures/fig2_heatmap_degs.png")


# ══════════════════════════════════════════════════════
# FIGURE 3 — Dot plot
# ══════════════════════════════════════════════════════
print("\n[3/4] Dot plot...")

all_marker_genes = []
for ct in cell_order:
    for g in MARKERS[ct]:
        if g in adata_raw.var_names and g not in all_marker_genes:
            all_marker_genes.append(g)

mean_expr = np.zeros((len(cell_order), len(all_marker_genes)))
pct_expr  = np.zeros((len(cell_order), len(all_marker_genes)))

for i, ct in enumerate(cell_order):
    mask = adata_raw.obs["cell_type"] == ct
    sub  = adata_raw[mask][:, all_marker_genes]
    vals = sub.X.toarray() if hasattr(sub.X, "toarray") else sub.X
    mean_expr[i] = vals.mean(axis=0)
    pct_expr[i]  = (vals > 0).mean(axis=0) * 100

fig, ax = plt.subplots(figsize=(15, 5.5), facecolor="#0f0f1a")
ax.set_facecolor("#1a1a2e")

vmax = mean_expr.max()
for i, ct in enumerate(cell_order):
    for j, gene in enumerate(all_marker_genes):
        size      = (pct_expr[i, j] / 100) * 500
        color_val = mean_expr[i, j] / vmax
        color     = plt.cm.plasma(color_val)
        ax.scatter(j, i, s=size, color=color,
                   edgecolors="#444466", linewidth=0.4, zorder=3)

# Colorbar
sm = plt.cm.ScalarMappable(cmap="plasma",
                            norm=plt.Normalize(0, vmax))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
cbar.set_label("Mean expression", color="#e0e0ff")
cbar.ax.yaxis.set_tick_params(color="#aaaacc")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaacc")

# Gene group separators
group_sizes = [len(MARKERS[ct]) for ct in cell_order]
boundaries  = np.cumsum(group_sizes)[:-1] - 0.5
for b in boundaries:
    ax.axvline(b, color="#444466", lw=1, ls="--", alpha=0.6)

# Cell type group separators (horizontal)
for i in range(1, len(cell_order)):
    ax.axhline(i - 0.5, color="#444466", lw=0.6, alpha=0.4)

ax.set_xticks(range(len(all_marker_genes)))
ax.set_xticklabels(all_marker_genes, rotation=45,
                   ha="right", fontsize=9, color="#e0e0ff")
ax.set_yticks(range(len(cell_order)))
ax.set_yticklabels(cell_order, fontsize=10, color="#e0e0ff")
ax.set(title="Dot Plot — Marker Gene Expression per Cell Type",
       xlabel="Gene", ylabel="Cell Type")
ax.title.set_color("#e0e0ff")
ax.xaxis.label.set_color("#e0e0ff")
ax.yaxis.label.set_color("#e0e0ff")

# Color gene labels by cell type
gene_to_ct = {}
for ct in cell_order:
    for g in MARKERS[ct]:
        gene_to_ct[g] = ct
for xtick in ax.get_xticklabels():
    g  = xtick.get_text()
    ct = gene_to_ct.get(g)
    if ct:
        xtick.set_color(PALETTE[ct])

# Size legend
sizes_leg  = [100, 250, 500]
labels_leg = ["25%", "50%", "100%"]
handles_leg = [plt.scatter([], [], s=s, color="white",
                           edgecolors="#888", label=l)
               for s, l in zip(sizes_leg, labels_leg)]
ax.legend(handles=handles_leg, title="% Expressing",
          bbox_to_anchor=(1.01, 1), loc="upper left",
          fontsize=9, title_fontsize=10,
          framealpha=0.2, edgecolor="#444466",
          labelcolor="#e0e0ff")

plt.tight_layout()
plt.savefig("results/figures/fig3_dotplot.png",
            dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("  Saved: results/figures/fig3_dotplot.png")


# ══════════════════════════════════════════════════════
# FIGURE 4 — ML Dashboard
# ══════════════════════════════════════════════════════
print("\n[4/4] ML dashboard...")

X  = adata.X if not hasattr(adata.X, "toarray") else adata.X.toarray()
le = LabelEncoder()
y  = le.fit_transform(adata.obs["leiden"].values)

pca50 = skPCA(n_components=50, random_state=42)
X_pca = pca50.fit_transform(X)

rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                            random_state=42, n_jobs=-1)
rf.fit(X_pca, y)
y_pred   = rf.predict(X_pca)
gene_imp = pd.read_csv("results/ml/gene_importance.csv")
cv_df    = pd.read_csv("results/ml/cv_results.csv")

fig = plt.figure(figsize=(20, 7), facecolor="#0f0f1a")
gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

# ── Panel A: CV performance bars ──────────────
ax0 = fig.add_subplot(gs[0])
ax0.set_facecolor("#1a1a2e")
x, w = np.arange(len(cv_df)), 0.35

b1 = ax0.bar(x - w/2, cv_df["Mean AUC"], w,
             yerr=cv_df["Std AUC"], capsize=5,
             color="#00b4d8", edgecolor="none", label="AUC")
b2 = ax0.bar(x + w/2, cv_df["Mean Acc"], w,
             yerr=cv_df["Std Acc"], capsize=5,
             color="#06d6a0", edgecolor="none", label="Accuracy")

ax0.set_ylim(0.88, 1.02)
ax0.set_xticks(x)
ax0.set_xticklabels(cv_df["Model"], fontsize=10, color="#e0e0ff")
ax0.set(title="A   5-Fold CV Performance", ylabel="Score")
ax0.title.set_color("#e0e0ff")
ax0.yaxis.label.set_color("#e0e0ff")
ax0.legend(fontsize=10, framealpha=0.2,
           edgecolor="#444466", labelcolor="#e0e0ff")
ax0.grid(axis="y", alpha=0.2, color="#333355")
ax0.tick_params(colors="#aaaacc")

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax0.text(bar.get_x() + bar.get_width() / 2,
             h + 0.002, f"{h:.3f}",
             ha="center", va="bottom",
             fontsize=9, color="#e0e0ff", fontweight="bold")

# ── Panel B: Confusion matrix ──────────────────
ax1 = fig.add_subplot(gs[1])
ax1.set_facecolor("#1a1a2e")

n_cls = len(le.classes_)
cm    = np.zeros((n_cls, n_cls), dtype=int)
for t, p in zip(y, y_pred):
    cm[t, p] += 1

im = ax1.imshow(cm, cmap="YlOrRd", aspect="auto")
cbar1 = plt.colorbar(im, ax=ax1, shrink=0.8)
cbar1.ax.yaxis.set_tick_params(color="#aaaacc")
plt.setp(cbar1.ax.yaxis.get_ticklabels(), color="#aaaacc")

short = [CELL_TYPES[c].split()[0] for c in le.classes_]
ax1.set_xticks(range(n_cls))
ax1.set_xticklabels(short, rotation=30, ha="right",
                    fontsize=9, color="#e0e0ff")
ax1.set_yticks(range(n_cls))
ax1.set_yticklabels(short, fontsize=9, color="#e0e0ff")

for i in range(n_cls):
    for j in range(n_cls):
        ax1.text(j, i, str(cm[i, j]),
                 ha="center", va="center", fontsize=10, fontweight="bold",
                 color="white" if cm[i, j] > cm.max() * 0.5 else "#333")

ax1.set(title="B   Confusion Matrix\n(Random Forest)",
        xlabel="Predicted", ylabel="True")
ax1.title.set_color("#e0e0ff")
ax1.xaxis.label.set_color("#e0e0ff")
ax1.yaxis.label.set_color("#e0e0ff")

# ── Panel C: Top 15 gene importances ──────────
ax2 = fig.add_subplot(gs[2])
ax2.set_facecolor("#1a1a2e")

top15 = gene_imp.head(15)
gene_to_ct = {g: ct for ct, gl in MARKERS.items() for g in gl}
bar_colors  = [PALETTE.get(gene_to_ct.get(g, ""), "#7f7f7f")
               for g in top15["gene"]]

ax2.barh(top15["gene"][::-1],
         top15["importance"][::-1],
         color=bar_colors[::-1], edgecolor="none", height=0.7)
ax2.set(title="C   Top 15 Predictive Genes\n(Random Forest)",
        xlabel="Feature Importance")
ax2.title.set_color("#e0e0ff")
ax2.xaxis.label.set_color("#e0e0ff")
ax2.tick_params(colors="#aaaacc")
ax2.grid(axis="x", alpha=0.2, color="#333355")

for ytick in ax2.get_yticklabels():
    g  = ytick.get_text()
    ct = gene_to_ct.get(g)
    ytick.set_color(PALETTE.get(ct, "#e0e0ff"))
    ytick.set_fontsize(9)

legend_els = [Patch(facecolor=PALETTE[ct], label=ct)
              for ct in cell_order]
ax2.legend(handles=legend_els, title="Cell Type",
           fontsize=7, title_fontsize=8,
           bbox_to_anchor=(1.01, 1), loc="upper left",
           framealpha=0.2, edgecolor="#444466",
           labelcolor="#e0e0ff")

plt.suptitle("ML Classification — PBMC 3k Immune Cell Type Prediction",
             fontsize=14, fontweight="bold", color="#e0e0ff", y=1.01)
plt.savefig("results/figures/fig4_ml_dashboard.png",
            dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("  Saved: results/figures/fig4_ml_dashboard.png")

print("\n" + "=" * 55)
print("  ALL FIGURES COMPLETE")
print("=" * 55)
print("""
  results/figures/
  ├── fig1_umap_named.png      UMAP with cell type names
  ├── fig2_heatmap_degs.png    DEG heatmap per cluster
  ├── fig3_dotplot.png         Dot plot all markers
  └── fig4_ml_dashboard.png    ML performance dashboard
""")