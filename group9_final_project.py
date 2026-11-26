"""
Linear Algebra for AI - Final Project (Group 9, BSIT-2114)
Title: Analyzing Gen Z Social Media Usage Behavior and Daily Watch-Time Patterns
       Through Artificial Intelligence and Linear Algebra
Task: supervised REGRESSION, target = daily_watch_min (minutes/day, continuous).

Files needed in the same folder:
  dataset_A.csv                       (Dataset A: group-provided, 130 rows, 7 predictors; skipped if absent)
  Dataset_B_GenZ.csv                  (Dataset B: 130 rows, 6 predictors + target; genz_id is excluded)
Dependencies: numpy, pandas, matplotlib, scikit-learn.   Run:  python group9_final_project.py
Everything is fitted on TRAIN only (scaler, PCA, OLS, Ridge). Test set is touched once at the end.
Outputs: printed results, results_log.txt, scree/pca/pred-vs-actual/residual PNGs per dataset.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler

RS, TARGET, TEST_SIZE, N_GENZ = 42, "daily_watch_min", 0.25, 130
BASE_DIR = Path(__file__).resolve().parent
np.set_printoptions(precision=4, suppress=True, linewidth=120)
LOG = open(BASE_DIR / "results_log.txt", "w")
def out(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
r2 = lambda a, b: float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())
bias = lambda A: np.column_stack([np.ones(len(A)), A])
def ols(A, t):                       # SVD-based least squares, no explicit inverse
    return np.linalg.lstsq(bias(A), t, rcond=None)[0]
def ridge(A, t, lam):                # (Z'Z + lam*I)b = Z't; intercept unpenalised (Z centred)
    b0 = t.mean(); b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (t - b0))
    return np.r_[b0, b]

# ---------------- load datasets ----------------
RENAME_B = {"record_id": "genz_id", "respondent_id": "genz_id", "age": "age_years", "num_platforms_used": "platforms_used",
            "avg_session_minutes": "avg_session_min", "night_usage": "night_usage_flag",
            "screen_time_before_sleep": "screen_before_sleep_min", "mental_health_score": "mental_health_score_1to10"}
def load_A():
    d = pd.read_csv(BASE_DIR / "dataset_A.csv")
    return d.drop(columns=[c for c in ("respondent_id", "record_id", "genz_id") if c in d.columns])
def load_B():
    for name in ("Dataset_B_GenZ.csv", "dataset_B_genz_clean.csv", "dataset_B_genz_sample.csv"):
        f = BASE_DIR / name
        if f.exists():
            break
    else:
        raise FileNotFoundError(
            "Dataset B CSV not found. Place Dataset_B_GenZ.csv in "
            f"{BASE_DIR}"
        )
    d = pd.read_csv(f).rename(columns=RENAME_B)
    return d.drop(columns=[c for c in ("genz_id",) if c in d.columns]).reset_index(drop=True)

def analyse(df, tag):
    F = [c for c in df.columns if c != TARGET]
    out("\n" + "=" * 78 + f"\nDATASET {tag}  |  n={len(df)}  p={len(F)}  target={TARGET}\n" + "=" * 78)
    out("Missing values:", int(df.isna().sum().sum()), "| duplicate rows:", int(df.duplicated().sum()))
    out("Zero-variance features:", [c for c in F if df[c].std() == 0] or "none")
    out(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())

    # --- 2.2 train/test split (before any preprocessing) ---
    X = df[F].to_numpy(float); y = df[TARGET].to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=RS)
    n, p = Xtr.shape
    out(f"\n[Split] seed={RS}  n_train={n}  n_test={len(Xte)}  ratio={1-TEST_SIZE:.0%}/{TEST_SIZE:.0%}")

    # --- 3.1 matrix representation ---
    gram_raw = Xtr.T @ Xtr
    out(f"\n[3.1] X_train^T shape {Xtr.T.shape}  (rows = features, cols = respondents); first 3 cols of row '{F[0]}':", Xtr.T[0, :3])
    out("\n[3.1] X_train", Xtr.shape, "X_test", Xte.shape, "| X'X shape", gram_raw.shape, "| y_train", ytr.shape)
    i, j = 0, 1
    out(f"Off-diagonal raw Gram entry ({F[i]}, {F[j]}) = {gram_raw[i, j]:.2f}  (sum over train rows of product of the two features)")
    xnew = Xte[0]; upd = gram_raw + np.outer(xnew, xnew)
    full = np.vstack([Xtr, xnew]); out("Rank-one update check ||(X_new'X_new) - (X'X + xx')||_F =",
                                       np.linalg.norm(full.T @ full - upd))

    # --- 3.2 vector spaces / rank ---
    rk = np.linalg.matrix_rank(Xtr); sv = np.linalg.svd(Xtr, compute_uv=False)
    out(f"\n[3.2] rank(X_train)={rk}  p={p}  independent columns: {rk == p}  (tol = max(n,p)*eps*sigma_max = {max(Xtr.shape)*np.finfo(float).eps*sv[0]:.2e})")
    dep = np.column_stack([Xtr, Xtr[:, 0] + Xtr[:, 1]])        # dependent-column demo
    out(f"Dependent-feature demo: add column {F[0]}+{F[1]} -> rank={np.linalg.matrix_rank(dep)} with p={dep.shape[1]};  "
        f"cond(G)={np.linalg.cond(dep.T @ dep):.2e}  (beta not unique; lstsq returns the minimum-norm solution)")

    # --- 3.3 standardisation (train only) ---
    mu = Xtr.mean(0); sd = Xtr.std(0, ddof=0); M = np.diag(1 / sd)
    out(f"      M invertible? all sigma>0: {bool((sd > 0).all())} | det(M)={np.linalg.det(M):.3e} | M^-1 = diag(sigma) -> M @ M^-1 = I: {np.allclose(M @ np.diag(sd), np.eye(p))}")
    sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    out("\n[3.3] mu :", {c: round(float(v), 3) for c, v in zip(F, mu)}); out("      sigma:", {c: round(float(v), 3) for c, v in zip(F, sd)})
    out("      M = diag(1/sigma) diag:", np.diag(M).round(4))
    z0 = (Xte[0] - mu) @ M
    out("      raw x0:", {c: round(float(v), 2) for c, v in zip(F, Xte[0])}); out("      z0 (train mu/sigma):", z0.round(3),
        "| matches StandardScaler:", np.allclose(z0, Zte[0]))
    out("      inverse transform recovers x0:", np.allclose(z0 @ np.diag(sd) + mu, Xte[0]))

    # --- 3.4 Gram, determinant, conditioning ---
    G = Ztr.T @ Ztr; sgn, ld = np.linalg.slogdet(G)
    out(f"\n[3.4] G=Z'Z shape {G.shape} | sign(det)={int(sgn)} log(det)={ld:.4f} det={np.linalg.det(G):.3e}"
        f" | rank(G)={np.linalg.matrix_rank(G)} | cond(G)={np.linalg.cond(G):.3f}")
    b_lstsq = ols(Ztr, ytr); b_pinv = np.linalg.pinv(bias(Ztr)) @ ytr
    b_ne = np.linalg.solve(bias(Ztr).T @ bias(Ztr), bias(Ztr).T @ ytr)
    Q, R = np.linalg.qr(bias(Ztr)); b_qr = np.linalg.solve(R, Q.T @ ytr)
    out("      lstsq vs pinv vs QR vs normal-eq max diff:", float(max(abs(b_lstsq-b_pinv).max(), abs(b_lstsq-b_qr).max(), abs(b_lstsq-b_ne).max())))

    # --- 3.5 eigen / PCA ---
    C = np.cov(Ztr, rowvar=False); w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    ratio = w / w.sum(); cum = np.cumsum(ratio)
    out("\n[3.5] eigenvalues:", w); out("      explained ratio:", ratio); out("      cumulative:", cum)
    out("      residual ||Cv1 - lambda1 v1||_2 =", float(np.linalg.norm(C @ V[:, 0] - w[0] * V[:, 0])))
    out("      PC1 loadings:", {c: round(float(v), 3) for c, v in zip(F, V[:, 0])})
    out("      PC2 loadings:", {c: round(float(v), 3) for c, v in zip(F, V[:, 1])})

    # --- 3.6 diagonalisation / reduction ---
    out(f"\n[3.6] V {V.shape}, Lambda {(p, p)} | ||C - V L V'||_F = {np.linalg.norm(C - V @ np.diag(w) @ V.T):.2e}")
    k = int(np.argmax(cum >= 0.95) + 1); Vk = V[:, :k]; Ptr, Pte = Ztr @ Vk, Zte @ Vk
    out(f"      smallest k with >=95% variance: k={k} (cum={cum[k-1]:.4f}) | Z_train {Ptr.shape} Z_test {Pte.shape}"
        f" | information lost {1-cum[k-1]:.2%}")

    # Kaiser rule: keep PCs with eigenvalue > 1 on standardised data
    k_alt = int((w > 1).sum()); k_alt = min(k_alt, p - 1) if k_alt >= p else max(k_alt, 1)
    out(f"      Kaiser alternative (eigenvalue > 1): k_alt={k_alt} (cum={cum[k_alt-1]:.4f}) | 95% rule k={k} -> {'NO reduction (k = p)' if k == p else 'reduction'}")

    # --- 4 models ---
    bf, bp = ols(Ztr, ytr), ols(Ptr, ytr)
    pf, pp = bias(Zte) @ bf, bias(Pte) @ bp; base = np.full(len(yte), ytr.mean())
    # Ridge lambda by 5-fold CV on train only
    lams = np.logspace(-2, 3, 20); kf = KFold(5, shuffle=True, random_state=RS); cv = []
    for lam in lams:
        e = []
        for a, b in kf.split(Ztr):
            sc2 = StandardScaler().fit(Xtr[a]); A, B = sc2.transform(Xtr[a]), sc2.transform(Xtr[b])
            e.append(rmse(ytr[b], bias(B) @ ridge(A, ytr[a], lam)))
        cv.append(np.mean(e))
    lam_best = float(lams[int(np.argmin(cv))]); br = ridge(Ztr, ytr, lam_best); pr = bias(Zte) @ br
    out(f"\n[4] beta_full (intercept first): {bf}")
    out(f"    Ridge lambda (5-fold CV on train) = {lam_best:.3f}")
    ba = ols((Ztr @ V[:, :k_alt]), ytr); pa = bias(Zte @ V[:, :k_alt]) @ ba
    rows = [("Full standardized OLS", p, pf), (f"PCA-reduced OLS (95% rule, k={k})", k, pp), (f"PCA-reduced OLS (Kaiser, k={k_alt})", k_alt, pa), (f"Ridge (lambda={lam_best:.2f})", p, pr), ("Mean baseline", 0, base)]
    out("\n    Model | predictors | test RMSE (min) | test R2")
    for nm, pk, v in rows: out(f"    {nm} | {pk} | {rmse(yte, v):.2f} | {r2(yte, v):.4f}")

    best = min(rows[:3], key=lambda r: round(rmse(yte, r[2]), 4))
    out(f"    Best of the OLS variants by test RMSE: {best[0]}")
    out("    PCA k-sweep (OLS on first k PCs): k | cum.var | test RMSE | test R2")
    for kk in range(1, p + 1):
        bk = ols(Ztr @ V[:, :kk], ytr); pk_ = bias(Zte @ V[:, :kk]) @ bk
        out(f"      {kk} | {cum[kk-1]:.4f} | {rmse(yte, pk_):.2f} | {r2(yte, pk_):.4f}")

    zi = (Xte[0] - sc.mean_) / sc.scale_; yhat = float(np.r_[1, zi] @ bf)
    out(f"\n[4.5] inference: x0{Xte[0].shape} -> z{zi.shape} -> [1,z]{np.r_[1, zi].shape} . beta{bf.shape} = {yhat:.2f} min | actual {yte[0]:.2f}")
    if k < p: out(f"      PCA path: z@V_k {(zi @ Vk).shape} -> prediction {float(np.r_[1, zi @ Vk] @ bp):.2f}")

    # error analysis by target tercile
    res = yte - pf; q = np.quantile(yte, [1/3, 2/3]); bins = np.digitize(yte, q)
    out("\n[4.6] RMSE by target tercile (low/mid/high):", [round(rmse(yte[bins == b], pf[bins == b]), 2) for b in range(3)])
    out("      residual mean/std:", round(res.mean(), 2), round(res.std(), 2))

    # ---- plots ----
    t = tag.lower()
    plt.figure(figsize=(6, 4)); plt.plot(range(1, p + 1), ratio, "o-", label="per component"); plt.plot(range(1, p + 1), cum, "s--", label="cumulative")
    plt.axhline(0.95, color="gray", ls=":"); plt.xticks(range(1, p + 1)); plt.xlabel("Principal component"); plt.ylabel("Explained variance ratio")
    plt.title(f"Scree plot - Dataset {tag}"); plt.legend(); plt.tight_layout(); plt.savefig(BASE_DIR / f"scree_{t}.png", dpi=170); plt.close()
    plt.figure(figsize=(6, 4.5)); s = plt.scatter(Ptr[:, 0], Ptr[:, 1], c=ytr, cmap="viridis", s=14, alpha=.85); plt.colorbar(s, label="daily_watch_min")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"Train data on PC1-PC2 - Dataset {tag}"); plt.tight_layout(); plt.savefig(BASE_DIR / f"pca_{t}.png", dpi=170); plt.close()
    plt.figure(figsize=(5.5, 5)); plt.scatter(yte, pf, s=14, alpha=.8); lo, hi = min(yte.min(), pf.min()), max(yte.max(), pf.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="y = x"); plt.xlabel("Actual (min/day)"); plt.ylabel("Predicted (min/day)")
    plt.title(f"Predicted vs actual - Dataset {tag}"); plt.legend(); plt.tight_layout(); plt.savefig(BASE_DIR / f"pred_vs_actual_{t}.png", dpi=170); plt.close()
    plt.figure(figsize=(5.5, 4)); plt.scatter(pf, res, s=14, alpha=.8); plt.axhline(0, color="r", ls="--"); plt.xlabel("Predicted"); plt.ylabel("Residual")
    plt.title(f"Residuals - Dataset {tag}"); plt.tight_layout(); plt.savefig(BASE_DIR / f"residuals_{t}.png", dpi=170); plt.close()

if __name__ == "__main__":
    if (BASE_DIR / "dataset_A.csv").exists(): analyse(load_A(), "A")
    else: out("dataset_A.csv not found - skipping Dataset A")
    analyse(load_B(), "B")
    LOG.close(); print("\nDone. See results_log.txt and the PNG files.")