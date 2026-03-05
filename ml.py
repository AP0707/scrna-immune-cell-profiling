import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, roc_auc_score,
                             RocCurveDisplay, ConfusionMatrixDisplay)
from sklearn.decomposition import PCA as skPCA
import os

os.makedirs("results/ml", exist_ok=True)

print("=" * 50)
print("  STEP 4 - ML CLASSIFICATION")
print("=" * 50)

print("\n[1/5] Loading data...")
adata = sc.read_h5ad("data/clustered.h5ad")
print(f"  {adata.n_obs} cells x {adata.n_vars} genes")
print(f"  Clusters: {sorted(adata.obs['leiden'].unique().tolist())}")

# Feature matrix
X = adata.X if not hasattr(adata.X, "toarray") else adata.X.toarray()
le = LabelEncoder()
y  = le.fit_transform(adata.obs["leiden"].values)
print(f"  Classes : {list(le.classes_)}")

# Reduce to 50 PCs
print("\n[2/5] Reducing to 50 PCs for ML features...")
pca = skPCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(X)
print(f"  Feature matrix: {X_pca.shape}")

# 5-fold cross validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[3/5] Training Random Forest + SVM (5-fold CV)...")
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10,
        random_state=42, n_jobs=-1),
    "SVM (RBF)": SVC(
        kernel="rbf", C=1.0, gamma="scale",
        probability=True, random_state=42),
}

rows = []
for name, clf in models.items():
    auc = cross_val_score(clf, X_pca, y, cv=cv,
                          scoring="roc_auc_ovr", n_jobs=-1)
    acc = cross_val_score(clf, X_pca, y, cv=cv,
                          scoring="accuracy", n_jobs=-1)
    rows.append({
        "Model"   : name,
        "Mean AUC": round(auc.mean(), 4),
        "Std AUC" : round(auc.std(),  4),
        "Mean Acc": round(acc.mean(), 4),
        "Std Acc" : round(acc.std(),  4),
    })
    print(f"  {name:20s}  AUC={auc.mean():.4f}±{auc.std():.4f}  "
          f"Acc={acc.mean():.4f}±{acc.std():.4f}")

cv_df = pd.DataFrame(rows)
cv_df.to_csv("results/ml/cv_results.csv", index=False)
print("  Saved: results/ml/cv_results.csv")

print("\n[4/5] Full fit - confusion matrix & feature importance...")
rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                            random_state=42, n_jobs=-1)
rf.fit(X_pca, y)
y_pred = rf.predict(X_pca)

print("\n  Classification Report (Random Forest):")
print(classification_report(y, y_pred,
      target_names=[f"Cluster {c}" for c in le.classes_]))

# Confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y, y_pred,
    display_labels=[f"C{c}" for c in le.classes_],
    ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.savefig("results/ml/confusion_matrix.png", dpi=150)
plt.close()
print("  Saved: results/ml/confusion_matrix.png")

# Feature importance (top 20 PCs)
imp = rf.feature_importances_
top_idx = np.argsort(imp)[::-1][:20]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(20), imp[top_idx], color="#4C72B0", edgecolor="white")
ax.set_xticks(range(20))
ax.set_xticklabels([f"PC{i+1}" for i in top_idx], rotation=45, ha="right")
ax.set(title="Top 20 PC Feature Importances - Random Forest",
       xlabel="Principal Component", ylabel="Importance")
plt.tight_layout()
plt.savefig("results/ml/feature_importance.png", dpi=150)
plt.close()
print("  Saved: results/ml/feature_importance.png")

print("\n[5/5] Gene-level importance...")
rf_gene = RandomForestClassifier(n_estimators=100, max_depth=8,
                                 random_state=42, n_jobs=-1)
rf_gene.fit(X, y)

gene_imp = pd.DataFrame({
    "gene"      : adata.var_names,
    "importance": rf_gene.feature_importances_
}).sort_values("importance", ascending=False)

gene_imp.to_csv("results/ml/gene_importance.csv", index=False)

top20 = gene_imp.head(20)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top20["gene"][::-1], top20["importance"][::-1],
        color="#C44E52", edgecolor="white")
ax.set(title="Top 20 Genes by Importance - Random Forest",
       xlabel="Feature Importance", ylabel="Gene")
plt.tight_layout()
plt.savefig("results/ml/gene_importance.png", dpi=150)
plt.close()
print("  Saved: results/ml/gene_importance.png")
print("  Saved: results/ml/gene_importance.csv")

print("\n" + "=" * 50)
print("  ML COMPLETE - FULL PIPELINE DONE!")
print("=" * 50)
print("\n  CV Results Summary:")
print(cv_df.to_string(index=False))
print("""
  Output files:
  results/ml/cv_results.csv
  results/ml/confusion_matrix.png
  results/ml/feature_importance.png
  results/ml/gene_importance.png
  results/ml/gene_importance.csv
""")
print("  ALL 4 STEPS COMPLETE!")