# -*- coding: utf-8 -*-
"""
Benchmark of nine estimators on the 70 traceable sites (14 metals, C/N donors).

Eight machine-learning algorithms and the three-term composite descriptor are
scored on the same points under two splits:

    leave one metal out   the metal is the held-out unit, which is how the
                          screen is used (on metals nobody has computed)
    random ten-fold       other environments of the same metal stay in the
                          training set, so this measures interpolation

Two targets:

    regression      signed dGstep (*NO -> *NHO), scored R2 and MAE
    classification  |dGstep| <= 0.30 eV, scored precision, recall, AUC and the
                    number of good sites among the top twenty

    python benchmark_on_clean.py           print
    python benchmark_on_clean.py --csv     also write outputs/benchmark_*.csv

ASCII only. LF endings.
"""
import csv
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.svm import SVR, SVC
from sklearn.gaussian_process import (GaussianProcessRegressor,
                                      GaussianProcessClassifier)
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import (ExtraTreesRegressor, ExtraTreesClassifier,
                              AdaBoostRegressor, AdaBoostClassifier,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "element_features.csv")
OUTDIR = os.path.join(ROOT, "outputs")
# W: the diagonal *NO energy came from the wrong folder (see data_flag).
# Hg: computed after the benchmark was fixed; the paper reports 14 metals.
EXCLUDE = {"W", "Hg"}
CLIP, THR = 1.5, 0.30

# The 70 benchmark sites and the order in which they were fitted. Tree
# ensembles (bootstrap, subsampling) and the random ten-fold split depend on
# row order, so the published numbers are reproduced only in this order.
ORDER = [(r["metal"], r["donors"]) for r in csv.DictReader(
    open(os.path.join(ROOT, "data", "benchmark_sites.csv"), encoding="utf-8-sig"))]
num = lambda x: float(x) if x not in ("", None) else None
rows = [r for r in csv.DictReader(
    open(os.path.join(ROOT, "data", "full_database.csv"), encoding="utf-8-sig"))
    if num(r["dGstep_pub"]) is not None and abs(num(r["dGstep_pub"])) <= CLIP
    and r["metal"] not in EXCLUDE and r["in_domain"] == "1"]
assert sorted((r["metal"], r["donors"]) for r in rows) == sorted(ORDER)
rows.sort(key=lambda r: ORDER.index((r["metal"], r["donors"])))
EL = {r["symbol"]: r for r in csv.DictReader(open(CACHE, encoding="utf-8-sig"))}

Ysig = np.array([num(r["dGstep_pub"]) for r in rows])
Y = np.abs(Ysig)
lab = (Y <= THR).astype(int)
G = np.array([r["metal"] for r in rows])
MET = sorted(set(G))

EFEAT = ["covalent_radius_pyykko", "atomic_radius", "dipole_polarizability",
         "ionenergies_1", "nvalence", "en_pauling", "en_allen",
         "heat_of_formation"]
X = np.column_stack(
    [np.array([float(EL[r["metal"]].get(f) or np.nan) for r in rows])
     for f in EFEAT]
    + [np.array([float(r[c]) for r in rows])
       for c in ("d_count", "lfse", "D_arr", "n_hetero", "chi_donor", "r_donor")])
X = np.where(np.isnan(X), np.nanmedian(X, 0), X)

rc = np.array([float(EL[r["metal"]]["covalent_radius_pyykko"]) / 100 for r in rows])
d = np.array([float(r["d_count"]) for r in rows])
lf = np.array([float(r["lfse"]) for r in rows])
chD = np.array([float(r["chi_donor"]) for r in rows])
eta = np.array([float(r["D_arr"]) * float(r["sigma_M"]) for r in rows])
COMP = np.column_stack([rc * chD, lf / np.maximum(d, 1), eta])

sc = lambda m: make_pipeline(StandardScaler(), m)
ker = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-2)
REG = {
    "XGBoost": None,
    "ExtraTrees": ExtraTreesRegressor(500, max_features=0.5, random_state=0),
    "AdaBoost": AdaBoostRegressor(n_estimators=300, learning_rate=0.05,
                                  random_state=0),
    "RandomForest": RandomForestRegressor(400, max_depth=4, random_state=0),
    "KNN": sc(KNeighborsRegressor(5, weights="distance")),
    "SVR": sc(SVR(C=10.0, epsilon=0.05, gamma="scale")),
    "GPR": sc(GaussianProcessRegressor(kernel=ker, alpha=1e-6,
                                       normalize_y=True, random_state=0)),
    "MLP": sc(MLPRegressor((64, 32), alpha=1e-2, max_iter=4000,
                           random_state=0)),
}
CLF = {
    "XGBoost": None,
    "ExtraTrees": ExtraTreesClassifier(500, max_features=0.5, random_state=0,
                                       class_weight="balanced"),
    "AdaBoost": AdaBoostClassifier(n_estimators=300, learning_rate=0.05,
                                   random_state=0),
    "RandomForest": RandomForestClassifier(400, max_depth=4, random_state=0,
                                           class_weight="balanced_subsample"),
    "KNN": sc(KNeighborsClassifier(5, weights="distance")),
    "SVC": sc(SVC(C=10.0, gamma="scale", probability=True, random_state=0)),
    "GPC": sc(GaussianProcessClassifier(kernel=ker, random_state=0)),
    "MLP": sc(MLPClassifier((64, 32), alpha=1e-2, max_iter=4000,
                            random_state=0)),
}
try:
    from xgboost import XGBRegressor, XGBClassifier
    REG["XGBoost"] = XGBRegressor(n_estimators=400, max_depth=2,
                                  learning_rate=0.03, subsample=0.9,
                                  colsample_bytree=0.9, random_state=0,
                                  verbosity=0)
    CLF["XGBoost"] = XGBClassifier(n_estimators=400, max_depth=2,
                                   learning_rate=0.03, subsample=0.9,
                                   colsample_bytree=0.9, random_state=0,
                                   verbosity=0, eval_metric="logloss")
except Exception:
    REG.pop("XGBoost"), CLF.pop("XGBoost")
REG = {k: v for k, v in REG.items() if v is not None}
CLF = {k: v for k, v in CLF.items() if v is not None}

r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("=" * 78)
print(f"{len(rows)} sites, {len(MET)} metals, {int(lab.sum())} good "
      f"(|dGstep| <= {THR} eV), leave-one-metal-out throughout")
print("=" * 78)

print("\nregression on signed dGstep")
print("-" * 78)
print(f"  {'model':16s}{'LOMO R2':>10s}{'MAE eV':>9s}")
res = []
PERSITE = {}          # per-site leave-one-metal-out absolute error
RANDOM = {}           # the same estimators under a random ten-fold split
for name, est in REG.items():
    p = np.empty(len(Y))
    for m in MET:
        te = G == m
        e = clone(est)
        e.fit(X[~te], Ysig[~te])
        p[te] = e.predict(X[te])
    PERSITE[name] = np.abs(Ysig - p)
    # the same estimator under a random ten-fold split, on the same points.
    # That split leaves other environments of the same metal in the training
    # set, so it answers a different question from the one the screen asks.
    from sklearn.model_selection import KFold
    pr = np.empty(len(Y))
    for tr_i, te_i in KFold(10, shuffle=True, random_state=0).split(X):
        pr[te_i] = clone(est).fit(X[tr_i], Ysig[tr_i]).predict(X[te_i])
    RANDOM[name] = (r2(Ysig, pr), float(np.abs(Ysig - pr).mean()))
    res.append((name, r2(Ysig, p), float(np.abs(Ysig - p).mean())))
A = np.column_stack([COMP, np.ones(len(Y))])
pc = np.empty(len(Y))
for m in MET:
    te = G == m
    b = np.linalg.lstsq(A[~te], Ysig[~te], rcond=None)[0]
    pc[te] = A[te] @ b
res.append(("composite (3 term)", r2(Ysig, pc), float(np.abs(Ysig - pc).mean())))
PERSITE["composite"] = np.abs(Ysig - pc)
prc = np.empty(len(Y))
for tr_i, te_i in KFold(10, shuffle=True, random_state=0).split(A):
    b = np.linalg.lstsq(A[tr_i], Ysig[tr_i], rcond=None)[0]
    prc[te_i] = A[te_i] @ b
RANDOM["composite"] = (r2(Ysig, prc), float(np.abs(Ysig - prc).mean()))
if "--csv" in sys.argv:
    # both splits on the same points, one row per estimator
    fp = os.path.join(OUTDIR, "benchmark_two_splits.csv")
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "LOMO_R2", "LOMO_MAE_eV",
                    "random10fold_R2", "random10fold_MAE_eV"])
        for n_, a, b_ in sorted(res, key=lambda t: -t[1]):
            k = "composite" if n_.startswith("composite") else n_
            rr_, rm = RANDOM[k]
            w.writerow([n_, f"{a:.3f}", f"{b_:.3f}", f"{rr_:.3f}", f"{rm:.3f}"])
    print(f"  wrote {fp}")
if "--csv" in sys.argv:
    # leave-one-metal-out absolute error, one column per estimator and one
    # row per site, so the spread within an estimator can be compared with
    # the spread between them
    fp = os.path.join(OUTDIR, "benchmark_lomo_abs_error.csv")
    names = list(PERSITE)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metal", "donors"] + names)
        for i in range(len(Y)):
            w.writerow([G[i], rows[i]["donors"]]
                       + [f"{PERSITE[n][i]:.4f}" for n in names])
    print(f"  wrote {fp}  ({len(Y)} sites x {len(names)} estimators)")
for n_, a, b_ in sorted(res, key=lambda t: -t[1]):
    star = "  <--" if n_.startswith("composite") else ""
    print(f"  {n_:16s}{a:10.3f}{b_:9.3f}{star}")

print("\nclassification, |dGstep| <= 0.30 eV")
print("-" * 78)
print(f"  {'model':16s}{'prec':>7s}{'recall':>8s}{'AUC':>8s}{'top20':>8s}")
out = []
for name, est in CLF.items():
    pr = np.zeros(len(lab))
    pd_ = np.zeros(len(lab), int)
    for m in MET:
        te = G == m
        if len(set(lab[~te])) < 2:
            pr[te] = pd_[te] = lab[~te][0]
            continue
        e = clone(est)
        e.fit(X[~te], lab[~te])
        pd_[te] = e.predict(X[te])
        pr[te] = e.predict_proba(X[te])[:, list(e.classes_).index(1)]
    tp = ((pd_ == 1) & (lab == 1)).sum()
    fp = ((pd_ == 1) & (lab == 0)).sum()
    fn = ((pd_ == 0) & (lab == 1)).sum()
    o = np.argsort(-pr)[:20]
    out.append((name, tp / max(tp + fp, 1), tp / max(tp + fn, 1),
                roc_auc_score(lab, pr), int(lab[o].sum())))
o = np.argsort(np.abs(pc))[:20]
out.append(("composite (3 term)", np.nan, np.nan,
            roc_auc_score(lab, -np.abs(pc)), int(lab[o].sum())))
for n_, a, b_, c, k in sorted(out, key=lambda t: -t[3]):
    star = "  <--" if n_.startswith("composite") else ""
    aa = "     -" if np.isnan(a) else f"{a:7.2f}"
    bb = "      -" if np.isnan(b_) else f"{b_:8.2f}"
    print(f"  {n_:16s}{aa}{bb}{c:8.3f}{k:6d}/{int(lab.sum())}{star}")
print(f"  {'random':16s}{lab.mean():7.2f}{'':8s}{0.5:8.3f}"
      f"{20 * lab.mean():6.1f}/{int(lab.sum())}")
