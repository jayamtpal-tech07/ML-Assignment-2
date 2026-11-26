"""Run five classification models on a UCI Bank Marketing CSV.

Place bank-full.csv in data/ (semicolon separated), then run this script.
All imputers, encoders and scalers are fitted within each training fold.
"""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bank-full.csv"
OUT = ROOT / "results"
MODELS = ROOT / "model" / "saved"
SEED = 42

def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, sep=";")
    if "y" not in df.columns:
        raise ValueError("Expected UCI bank-full.csv, with target column 'y'.")
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    missing = df.isna().sum().to_dict()
    counts = df.y.value_counts().to_dict()
    (OUT / "data_audit.json").write_text(json.dumps({
        "rows_after_duplicate_removal": len(df), "duplicate_rows_removed": duplicates,
        "missing_values_by_column": missing, "target_counts": counts,
        "target_percent": (df.y.value_counts(normalize=True)*100).round(2).to_dict()
    }, indent=2))
    X, y = df.drop(columns="y"), (df.y == "yes").astype(int)
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.columns.difference(numeric).tolist()
    # Separate scaling for distance/linear models and unscaled tree/NB models.
    def preprocessor(scale):
        num_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scale", StandardScaler()))
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore"))])
        # Dense output supports GaussianNB; the one-hot bank data remains modest in size.
        return ColumnTransformer([
            ("num", Pipeline(num_steps), numeric),
            ("cat", cat, categorical)], sparse_threshold=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.20, random_state=SEED,
        stratify=y)
    models = {
        "Logistic Regression": Pipeline([("prep", preprocessor(True)),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED))]),
        "Decision Tree": Pipeline([("prep", preprocessor(False)),
            ("model", DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5, random_state=SEED))]),
        "kNN": Pipeline([("prep", preprocessor(True)),
            ("model", KNeighborsClassifier(n_neighbors=9, weights="distance"))]),
        "Naive Bayes": Pipeline([("prep", preprocessor(False)),
            ("model", GaussianNB())]),
        "Random Forest": Pipeline([("prep", preprocessor(False)),
            ("model", RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
    }
    rows=[]
    for name, pipe in models.items():
        print(f"Training {name}...", flush=True)
        pipe.fit(Xtr, ytr)
        pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
        rows.append({"ML Model Name":name, "Accuracy":accuracy_score(yte,pred),
            "AUC":roc_auc_score(yte,prob), "Precision":precision_score(yte,pred,zero_division=0),
            "Recall":recall_score(yte,pred,zero_division=0), "F1":f1_score(yte,pred,zero_division=0),
            "MCC":matthews_corrcoef(yte,pred)})
        joblib.dump(pipe, MODELS / (name.lower().replace(" ", "_")+".joblib"))
        ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["no","yes"],cmap="Blues")
        plt.title(f"{name} — holdout confusion matrix"); plt.tight_layout()
        plt.savefig(OUT / (name.lower().replace(" ", "_")+"_confusion.png"),dpi=160); plt.close()
    results=pd.DataFrame(rows)
    results.to_csv(OUT/"metrics.csv",index=False)
    ax=results.set_index("ML Model Name").plot(kind="bar",figsize=(12,6),ylim=(0,1),rot=18)
    ax.set_ylabel("Score"); ax.set_title("Holdout metrics by model"); ax.grid(axis="y",alpha=.25)
    plt.tight_layout(); plt.savefig(OUT/"metric_comparison.png",dpi=180); plt.close()
    # A held-out sample for reproducible prediction demonstrations; retains original fields.
    test=Xte.copy(); test["y"] = np.where(yte==1,"yes","no")
    test.sample(min(500,len(test)),random_state=SEED).to_csv(ROOT/"test_data.csv",index=False)
    print("\nMetrics (test split):\n",results.round(4).to_string(index=False))
    print("\nBest model by ROC AUC:",results.loc[results.AUC.idxmax(),"ML Model Name"])
    print("Audit:",OUT/"data_audit.json")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
