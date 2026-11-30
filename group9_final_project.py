"""
Linear Algebra for AI - Final Project (Group 9, BSIT-2114)
Gen Z social media watch-time: OLS, PCA and Ridge regression
Target: daily_watch_min (minutes per day)

Needs (same folder): Dataset_B_GenZ.csv  (dataset_A.csv optional)
Run: python group9_final_project.py
Writes: results_log_<tag>.txt and scree/pca/pred_vs_actual/residuals/weights PNGs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler

SEED, TARGET, TEST_SIZE = 42, "daily_watch_min", 0.20   # 0.20 -> 104 train / 26 test for 130 rows
BASE = Path(__file__).resolve().parent
ID_COLS = ["respondent_id", "record_id", "genz_id"]


# ---------------- helper functions ----------------
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def r2(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


def add_bias(A):
    return np.column_stack([np.ones(len(A)), A])


def ols(A, y):
    """Least squares through SVD (no explicit inverse)."""
    return np.linalg.lstsq(add_bias(A), y, rcond=None)[0]


def ridge(A, y, lam):
    """Solve (Z'Z + lam*I) b = Z'(y - mean); intercept is not penalised."""
    b0 = y.mean()
    b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - b0))
    return np.r_[b0, b]


def load(filename):
    df = pd.read_csv(BASE / filename)
    return df.drop(columns=[c for c in ID_COLS if c in df.columns])


# ---------------- main analysis ----------------
def analyse(df, tag):
    t = tag.lower()
    lines = []

    def log(*a):
        s = " ".join(str(v) for v in a)
        print(s)
        lines.append(s)

    log(f"===== DATASET {tag}: n={len(df)}, target={TARGET} =====")
    features = [c for c in df.columns if c != TARGET]
    X = df[features].to_numpy(float)
    y = df[TARGET].to_numpy(float)
    log("missing values:", int(df.isna().sum().sum()), "| duplicate rows:", int(df.duplicated().sum()))
    log("boundary checks (value at column min/max):",
        {c: int((df[c] == df[c].min()).sum() + (df[c] == df[c].max()).sum()) for c in df.columns})

    # 1) split first, then fit everything on TRAIN only
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)
    p = Xtr.shape[1]
    log("test_size =", TEST_SIZE, "| train", Xtr.shape, "| test", Xte.shape)

    # 2) rank and standardisation:  z = (x - mu) / sigma
    log("rank(X_train) =", np.linalg.matrix_rank(Xtr), "| p =", p)
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    log("train mean:", scaler.mean_.round(4), "| train std:", scaler.scale_.round(4))

    # correlations
    R = np.corrcoef(Xtr, rowvar=False)
    off = np.abs(R[~np.eye(p, dtype=bool)])
    log("largest |r| among predictors =", round(float(off.max()), 3))

    # 3) Gram matrix and conditioning
    G = Ztr.T @ Ztr
    sign, logdet = np.linalg.slogdet(G)
    log("det(G) =", f"{np.linalg.det(G):.4e}", "| ln det =", round(float(logdet), 4),
        "| cond(G) =", round(np.linalg.cond(G), 4))
    log("cond([1,X]) raw =", round(np.linalg.cond(add_bias(Xtr)), 2),
        "| cond Gram raw =", round(np.linalg.cond(add_bias(Xtr).T @ add_bias(Xtr)), 2))

    # 4) PCA by eigen-decomposition of the covariance matrix
    C = np.cov(Ztr, rowvar=False)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    cum = np.cumsum(w / w.sum())
    log("eigenvalues:", w.round(4))
    log("explained variance:", (w / w.sum()).round(4))
    log("cumulative variance:", cum.round(4))
    log("||C v1 - l1 v1|| =", f"{np.linalg.norm(C @ V[:, 0] - w[0] * V[:, 0]):.3e}",
        "| ||C - V L V'||_F =", f"{np.linalg.norm(C - V @ np.diag(w) @ V.T):.3e}")
    k95 = int(np.argmax(cum >= 0.95) + 1)
    kaiser = max(1, int((w > 1).sum()))
    log("k (95% rule) =", k95, "| k (Kaiser) =", kaiser)

    # 5) Ridge: choose lambda by 5-fold CV on the training set (scaler refit inside each fold)
    lams = np.logspace(-2, 3, 20)
    cv_err = []
    for lam_ in lams:
        errs = []
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(Xtr):
            sc = StandardScaler().fit(Xtr[a])
            beta = ridge(sc.transform(Xtr[a]), ytr[a], lam_)
            errs.append(rmse(ytr[b], add_bias(sc.transform(Xtr[b])) @ beta))
        cv_err.append(np.mean(errs))
    lam = float(lams[np.argmin(cv_err)])
    log("Ridge lambda (5-fold CV) =", round(lam, 3), "| CV RMSE ridge =", round(float(min(cv_err)), 2))
    ols_cv = []
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(Xtr):
        sc = StandardScaler().fit(Xtr[a])
        beta = ols(sc.transform(Xtr[a]), ytr[a])
        ols_cv.append(rmse(ytr[b], add_bias(sc.transform(Xtr[b])) @ beta))
    log("CV RMSE OLS =", round(float(np.mean(ols_cv)), 2))

    # 6) fit the models and predict the test set
    b_full = ols(Ztr, ytr)
    b_k95 = ols(Ztr @ V[:, :k95], ytr)
    b_kai = ols(Ztr @ V[:, :kaiser], ytr)
    b_rdg = ridge(Ztr, ytr, lam)
    preds = {
        "Full OLS": add_bias(Zte) @ b_full,
        f"PCA OLS (95%, k={k95})": add_bias(Zte @ V[:, :k95]) @ b_k95,
        f"PCA OLS (Kaiser, k={kaiser})": add_bias(Zte @ V[:, :kaiser]) @ b_kai,
        f"Ridge (lambda={lam:.2f})": add_bias(Zte) @ b_rdg,
        "Mean baseline": np.full(len(yte), ytr.mean()),
    }
    log("\nModel | test RMSE (min) | test MAE (min) | test R2")
    for name, pred in preds.items():
        log(f"{name} | {rmse(yte, pred):.2f} | {mae(yte, pred):.2f} | {r2(yte, pred):.4f}")
    log("PCA k-sweep (test RMSE / R2):",
        {k: (round(rmse(yte, add_bias(Zte @ V[:, :k]) @ ols(Ztr @ V[:, :k], ytr)), 2),
             round(r2(yte, add_bias(Zte @ V[:, :k]) @ ols(Ztr @ V[:, :k], ytr)), 3)) for k in range(1, p + 1)})
    log("standardized OLS coefficients [intercept, features...]:", b_full.round(4))
    for f, c in zip(features, b_full[1:]):
        log(f"   {f}: {c:.2f} min per SD")

    best = preds["Full OLS"]
    resid = yte - best
    log("residual mean =", round(float(resid.mean()), 2), "| std =", round(float(resid.std()), 2),
        "| max |resid| =", round(float(np.abs(resid).max()), 2))
    terc = pd.qcut(yte, 3, labels=False)
    for k, name in enumerate(("low", "mid", "high")):
        m = terc == k
        log(f"tercile {name} (n={int(m.sum())}) RMSE =", round(rmse(yte[m], best[m]), 2))

    # 7) plots
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, p + 1), w / w.sum(), "o-", label="per component")
    plt.plot(range(1, p + 1), cum, "s--", label="cumulative")
    plt.axhline(0.95, color="gray", ls=":")
    plt.xlabel("Principal component"); plt.ylabel("Explained variance ratio")
    plt.title(f"Scree plot - Dataset {tag}"); plt.legend(); plt.tight_layout()
    plt.savefig(BASE / f"scree_{t}.png", dpi=170); plt.close()

    scores = Ztr @ V[:, :2]
    plt.figure(figsize=(6, 5))
    sc_ = plt.scatter(scores[:, 0], scores[:, 1], c=ytr, s=14)
    plt.colorbar(sc_, label=TARGET)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"Training data on PC1/PC2 - Dataset {tag}")
    plt.tight_layout(); plt.savefig(BASE / f"pca_{t}.png", dpi=170); plt.close()

    plt.figure(figsize=(5.5, 5))
    plt.scatter(yte, best, s=14)
    lo, hi = min(yte.min(), best.min()), max(yte.max(), best.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="y = x")
    plt.xlabel("Actual (min/day)"); plt.ylabel("Predicted (min/day)")
    plt.title(f"Predicted vs actual - Dataset {tag}"); plt.legend(); plt.tight_layout()
    plt.savefig(BASE / f"pred_vs_actual_{t}.png", dpi=170); plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(best, resid, s=14); plt.axhline(0, color="r", ls="--")
    plt.xlabel("Predicted (min/day)"); plt.ylabel("Residual (min)")
    plt.title(f"Test residuals - Dataset {tag}"); plt.tight_layout()
    plt.savefig(BASE / f"residuals_{t}.png", dpi=170); plt.close()

    plt.figure(figsize=(7, 4))
    plt.barh(features, b_full[1:]); plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("Minutes of daily watch time per SD of feature")
    plt.title(f"Standardized OLS weights - Dataset {tag}"); plt.tight_layout()
    plt.savefig(BASE / f"weights_{t}.png", dpi=170); plt.close()

    (BASE / f"results_log_{t}.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    if (BASE / "dataset_A.csv").exists():
        analyse(load("dataset_A.csv"), "A")
    analyse(load("Dataset_B_GenZ.csv"), "B")
    print("\nDone. PNG files and results_log_*.txt saved in the script folder.")