import os, time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay)
warnings.filterwarnings("ignore")

DATA, OUT, SEED, TUNE_N = "aada_unified.csv", "results", 42, 10000
os.makedirs(OUT, exist_ok=True)
CLASSES = ["Stone Age", "Bronze Age", "Iron Age"]

# ---------- 1. load + EDA ----------
df = pd.read_csv(DATA)
y, groups = df["age"], df["site_id"].astype(str)
print(df.shape, "\n", y.value_counts())

y.value_counts().reindex(CLASSES).plot.bar(color=["#8c6d46", "#c9822b", "#5b6770"], rot=0)
plt.title("Class balance"); plt.ylabel("rows"); plt.tight_layout(); plt.savefig(f"{OUT}/eda_class_balance.png", dpi=150); plt.close()

pd.crosstab(df["material"], df["age"])[CLASSES].plot.barh(stacked=True, figsize=(9, 5), color=["#8c6d46", "#c9822b", "#5b6770"])
plt.title("Rows per material and age"); plt.tight_layout(); plt.savefig(f"{OUT}/eda_material_by_age.png", dpi=150); plt.close()

s = df.sample(min(len(df), 12000), random_state=SEED)
for a, c in zip(CLASSES, ["#8c6d46", "#c9822b", "#5b6770"]):
    d = s[s["age"] == a]; plt.scatter(d["X"], d["Y"], s=5, alpha=.5, c=c, label=a)
plt.legend(markerscale=3); plt.xlabel("X (longitude)"); plt.ylabel("Y (latitude)"); plt.title("Find locations by age")
plt.tight_layout(); plt.savefig(f"{OUT}/eda_map.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a_, col in zip(ax, ["Length (mm)", "Width (mm)", "Thickness (mm)"]):
    a_.boxplot([df.loc[df.age == c, col].dropna() for c in CLASSES], showfliers=False)
    a_.set_xticks([1, 2, 3]); a_.set_xticklabels(CLASSES, rotation=20); a_.set_title(col)
plt.tight_layout(); plt.savefig(f"{OUT}/eda_dimensions.png", dpi=150); plt.close()

# ---------- 2. split (stratified + grouped by site) ----------
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, y, groups))
assert set(groups.iloc[tr]).isdisjoint(groups.iloc[te])
print("train/test:", len(tr), len(te)); print(y.iloc[te].value_counts(normalize=True).round(3).to_dict())

# ---------- 3. feature sets + preprocessing ----------
NUM = ["Certainty", "Integrity", "Length (mm)", "Width (mm)", "Thickness (mm)", "Fragment length (mm)",
       "Fragment width (mm)", "Fragment thickness (mm)", "X", "Y", "z"]
FEATURES = {"A_all": (NUM, ["material"]), "B_no_material": (NUM, []), "C_location_only": (["X", "Y", "z"], [])}

def prep(num, cat):
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                               ("sc", StandardScaler())]), num)]
    if cat: parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    return ColumnTransformer(parts, sparse_threshold=0)

MODELS = {
    "kNN": (KNeighborsClassifier(), {"model__n_neighbors": [5, 15, 31], "model__weights": ["uniform", "distance"]}),
    "SVM": (SVC(kernel="rbf", class_weight="balanced"), {"model__C": [1, 10], "model__gamma": ["scale", 0.1]}),
    "LogReg": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"model__C": [0.1, 1, 10]}),
    "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                     {"model__max_depth": [5, 10, 20, None], "model__min_samples_leaf": [1, 5, 20]}),
}

# ---------- 4. train, tune, evaluate ----------
rng = np.random.RandomState(SEED)
sub = rng.choice(tr, min(TUNE_N, len(tr)), replace=False)       # subsample only for tuning
rows, preds, fitted = [], {}, {}

def evaluate(name, fs, yt, yp, secs, params):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    rows.append({"features": fs, "model": name, "accuracy": accuracy_score(yt, yp),
                 "balanced_acc": balanced_accuracy_score(yt, yp), "precision_macro": p, "recall_macro": r,
                 "f1_macro": f, "f1_weighted": f1_score(yt, yp, average="weighted"),
                 "f1_bronze": f1_score(yt, yp, labels=["Bronze Age"], average=None, zero_division=0)[0],
                 "best_params": str(params), "secs": round(secs, 1)})

for fs, (num, cat) in FEATURES.items():
    cols = num + cat
    Xtr, Xte, ytr, yte = df.iloc[tr][cols], df.iloc[te][cols], y.iloc[tr], y.iloc[te]
    base = Pipeline([("prep", prep(num, cat)), ("model", DummyClassifier(strategy="most_frequent"))]).fit(Xtr, ytr)
    evaluate("Baseline(majority)", fs, yte, base.predict(Xte), 0, {})
    for name, (est, grid) in MODELS.items():
        t0 = time.time()
        pipe = Pipeline([("prep", prep(num, cat)), ("model", est)])
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedGroupKFold(3, shuffle=True, random_state=SEED))
        gs.fit(df.iloc[sub][cols], y.iloc[sub], groups=groups.iloc[sub])
        best = clone(pipe).set_params(**gs.best_params_).fit(Xtr, ytr)   # refit on full training set
        yp = best.predict(Xte)
        evaluate(name, fs, yte, yp, time.time() - t0, gs.best_params_)
        preds[(fs, name)], fitted[(fs, name)] = yp, best
        with open(f"{OUT}/report_{fs}_{name}.txt", "w") as fh:
            fh.write(classification_report(yte, yp, labels=CLASSES, digits=3, zero_division=0))
        print(f"{fs:16s} {name:13s} macroF1={rows[-1]['f1_macro']:.3f} acc={rows[-1]['accuracy']:.3f} ({rows[-1]['secs']}s)", flush=True)

res = pd.DataFrame(rows).round(4)
res.to_csv(f"{OUT}/results.csv", index=False)
print("\n", res.drop(columns=["best_params"]).to_string(index=False))

# ---------- 5. figures ----------
yte = y.iloc[te]
for fs in FEATURES:
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
    for a_, name in zip(ax, MODELS):
        cm = confusion_matrix(yte, preds[(fs, name)], labels=CLASSES, normalize="true")
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=a_, colorbar=False, values_format=".2f", cmap="Blues")
        a_.set_title(name); a_.tick_params(axis="x", rotation=25)
    fig.suptitle(f"Confusion matrices (row-normalised) - {fs}"); plt.tight_layout()
    plt.savefig(f"{OUT}/confusion_{fs}.png", dpi=150); plt.close()

piv = res[res.model != "Baseline(majority)"].pivot(index="model", columns="features", values="f1_macro")
piv.plot.bar(rot=0, figsize=(8, 4.5)); plt.ylabel("macro F1 (test)"); plt.title("Macro F1 by model and feature set")
plt.tight_layout(); plt.savefig(f"{OUT}/f1_comparison.png", dpi=150); plt.close()

for fs in ["A_all", "B_no_material"]:
    pipe = fitted[(fs, "DecisionTree")]
    imp = pd.Series(pipe.named_steps["model"].feature_importances_,
                    index=pipe.named_steps["prep"].get_feature_names_out()).nlargest(10)[::-1]
    imp.plot.barh(figsize=(7, 4)); plt.title(f"Decision tree top features - {fs}")
    plt.tight_layout(); plt.savefig(f"{OUT}/tree_importance_{fs}.png", dpi=150); plt.close()
print("\nAll outputs saved in:", os.path.abspath(OUT))
