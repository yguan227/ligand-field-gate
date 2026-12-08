# -*- coding: utf-8 -*-
"""
The screen over the whole library: a prediction for every candidate, a
calibrated interval where the candidate lies inside the validated domain, and
no interval where it does not.

Training set: every site with a step energy, both protocols (the second one
shifted by --offset), W excluded (data_flag). Regressors and classifiers are
validated leave-one-metal-out, because the screen is used on metals nobody has
computed.

Tiers written to the output:

    A   scored, interval given (within the 95th percentile of the
        leave-one-metal-out nearest-neighbour distance)
    C   scored, beyond the validated distance, no interval
    D   unscored, a donor element with no training data

Intervals are normalised split-conformal on the leave-one-metal-out residuals.
The empirical coverage is printed next to the nominal level.

dGstep is the single step *NO -> *NHO. It measures activity only where it runs
uphill, so the classifier is trained on four classes reduced to a label:

    uphill               dG > +0.05        good if also <= thr
    near_zero            |dG| <= 0.05      not resolvable, no label
    downhill_unresolved  -0.30 < dG <= 0   limiting step elsewhere, no label
    downhill_overbound   dG <= -0.30       *NO bound too strongly, bad

    python screen_all.py                   writes outputs/screen_all.csv

ASCII only. LF endings.
"""
import argparse
import csv
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from sklearn.base import clone
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              RandomForestClassifier, ExtraTreesClassifier)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "element_features.csv")
OUTDIR = os.path.join(ROOT, "outputs")

ap = argparse.ArgumentParser()
# shift added to the second-protocol step energies. The offset between the two
# protocols is not a constant (-0.017 to +0.987 eV on the sites computed under
# both), so none is applied by default.
ap.add_argument("--offset", type=float, default=0.0)
ap.add_argument("--thr", type=float, default=0.30)
ap.add_argument("--alpha", type=float, default=0.10, help="1-alpha coverage")
ap.add_argument("--top", type=int, default=25)
ap.add_argument("--out", default=os.path.join(OUTDIR, "screen_all.csv"))
A = ap.parse_args()

num = lambda x: float(x) if x not in ("", None) else None
DB = list(csv.DictReader(open(os.path.join(ROOT, "data", "full_database.csv"),
                              encoding="utf-8-sig")))
EL = {r["symbol"]: r for r in csv.DictReader(open(CACHE, encoding="utf-8-sig"))}

EFEAT = ["covalent_radius_pyykko", "atomic_radius", "dipole_polarizability",
         "ionenergies_1", "nvalence", "en_pauling", "en_allen",
         "heat_of_formation"]
DFEAT = ["d_count", "lfse", "D_arr", "n_hetero", "chi_donor", "r_donor"]


def feat(r):
    e = [float(EL[r["metal"]].get(f) or np.nan) for f in EFEAT]
    d = [float(r[c]) for c in DFEAT]
    eta = float(r["D_arr"]) * float(r["sigma_M"])
    # condition 2 as a number: how far past the 2.10 A cavity limit
    fit = float(EL[r["metal"]]["covalent_radius_pyykko"]) / 100.0 \
        + float(r["r_donor"]) - 2.10
    return e + d + [eta, fit]


usable = [r for r in DB if r["metal"] in EL]
TR, YS, GG, SRC = [], [], [], []
for r in usable:
    v = num(r["dGstep_pub"])
    if v is not None and abs(v) <= 1.5 and r["metal"] != "W":
        TR.append(r), YS.append(v), GG.append(r["metal"]), SRC.append("pub")
for r in usable:
    v = num(r["dGstep_asym"])
    if v is not None and num(r["dGstep_pub"]) is None:
        TR.append(r), YS.append(v + A.offset), GG.append(r["metal"])
        SRC.append("asym")

X = np.array([feat(r) for r in TR], float)
MED = np.nanmedian(X, 0)
X = np.where(np.isnan(X), MED, X)
y = np.array(YS)
G = np.array(GG)
MET = sorted(set(G))
# dGstep is one hydrogenation, *NO to *NHO, not the whole cascade, so it only
# measures activity where it runs uphill: a downhill step cannot be rate
# determining and the limiting step is then somewhere nobody has computed.
#
#   uphill               y > 0.05          good if also <= thr
#   near_zero            |y| <= 0.05       not resolvable, no label
#   downhill_unresolved  -0.30 < y <= 0    undetermined, no label
#   downhill_overbound   y <= -0.30        *NO held far too strongly, bad
#
# The regressor still sees every point; only the classifier drops the two
# classes that carry no verdict.
NEAR_ZERO, OVERBOUND = 0.05, -0.30
lab = ((y > NEAR_ZERO) & (y <= A.thr)).astype(int)
CL = (y > NEAR_ZERO) | (y <= OVERBOUND)
MU, SD = X.mean(0), X.std(0) + 1e-9
Z = (X - MU) / SD

TRAINED_DONORS = set(c for r in TR for c in r["donors"])
TRAINED_METALS = set(GG)
print("=" * 78)
print(f"training {len(TR)} sites, {len(MET)} metals, "
      f"pub {SRC.count('pub')} + asym {SRC.count('asym')} shifted {A.offset:+.3f}")
print(f"  donor elements with training data: {''.join(sorted(TRAINED_DONORS))}")
print(f"  positives {int(lab.sum())}/{len(lab)} at |dGstep| <= {A.thr}")
print("=" * 78)

ker = ConstantKernel(1.0) * RBF(2.0) + WhiteKernel(5e-2)
REG = {"RF": RandomForestRegressor(500, max_depth=6, random_state=0),
       "ET": ExtraTreesRegressor(500, max_features=0.6, random_state=0),
       "KNN": make_pipeline(StandardScaler(),
                            KNeighborsRegressor(5, weights="distance")),
       "GPR": make_pipeline(StandardScaler(),
                            GaussianProcessRegressor(kernel=ker, alpha=1e-6,
                                                     normalize_y=True,
                                                     random_state=0))}
CLF = {"RF": RandomForestClassifier(500, max_depth=6, random_state=0,
                                    class_weight="balanced_subsample"),
       "ET": ExtraTreesClassifier(500, max_features=0.6, random_state=0,
                                  class_weight="balanced")}
try:
    from xgboost import XGBRegressor, XGBClassifier
    REG["XGB"] = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03,
                              subsample=0.9, colsample_bytree=0.9,
                              random_state=0, verbosity=0)
    CLF["XGB"] = XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
                               subsample=0.9, colsample_bytree=0.9,
                               random_state=0, verbosity=0,
                               eval_metric="logloss")
except Exception:
    pass


def dom_dist(Q, ref):
    out = np.empty(len(Q))
    for i in range(0, len(Q), 512):
        b = Q[i:i + 512]
        dd = np.sqrt(((b[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
        out[i:i + 512] = np.sort(dd, 1)[:, min(4, ref.shape[0] - 1)]
    return out


# ------------------------------------------------ leave-one-metal-out residuals
oof = np.zeros((len(REG), len(y)))
oofp = np.zeros(len(y))
oofd = np.zeros(len(y))
for m in MET:
    te, tr = G == m, G != m
    for k, (nm, est) in enumerate(REG.items()):
        e = clone(est)
        e.fit(Z[tr], y[tr])
        oof[k, te] = e.predict(Z[te])
    trc = tr & CL
    if trc.any() and len(set(lab[trc])) > 1:
        oofp[te] = np.mean([clone(c).fit(Z[trc], lab[trc])
                            .predict_proba(Z[te])[:, 1] for c in CLF.values()], 0)
    else:
        oofp[te] = float(lab[trc][0]) if trc.any() else 0.0
    oofd[te] = dom_dist(Z[te], Z[tr])
mean_oof, spread_oof = oof.mean(0), oof.std(0)
resid = np.abs(y - mean_oof)
print(f"\nleave-one-metal-out, ensemble of {len(REG)}")
print(f"  R2 {1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}   "
      f"MAE {resid.mean():.3f} eV")
try:
    from sklearn.metrics import roc_auc_score
    print(f"  classifier AUC {roc_auc_score(lab[CL], oofp[CL]):.3f}"
          f"   on {int(CL.sum())} resolvable of {len(y)}")
except Exception:
    pass

# normalised split conformal. score = |residual| / (spread + eps)
EPS = 0.05
score = resid / (spread_oof + EPS)
qhat = float(np.quantile(score, min(1.0, (1 - A.alpha) * (1 + 1 / len(score)))))
half_oof = qhat * (spread_oof + EPS)
cov = float((resid <= half_oof).mean())
print(f"\nconformal interval, nominal {100 * (1 - A.alpha):.0f} percent")
print(f"  qhat {qhat:.2f}, empirical coverage {100 * cov:.1f} percent")
print(f"  median half width {np.median(half_oof):.3f} eV")
DMAX = float(np.quantile(oofd, 0.95))
print(f"  validated out to d_domain {DMAX:.2f} (95th pct of LOMO distances)")
print(f"  distance-error correlation {np.corrcoef(oofd, resid)[0, 1]:+.3f}, "
      f"spread-error {np.corrcoef(spread_oof, resid)[0, 1]:+.3f}")

# ------------------------------------------------------------ fit and predict
FIT = {nm: clone(e).fit(Z, y) for nm, e in REG.items()}
FITC = [clone(c).fit(Z[CL], lab[CL]) for c in CLF.values()]
Q = np.array([feat(r) for r in usable], float)
Q = np.where(np.isnan(Q), MED, Q)
Zq = (Q - MU) / SD
P = np.array([FIT[nm].predict(Zq) for nm in FIT])
pred, spread = P.mean(0), P.std(0)
prob = np.mean([c.predict_proba(Zq)[:, 1] for c in FITC], 0)
dd = dom_dist(Zq, Z)
half = qhat * (spread + EPS)

untrained = np.array([bool(set(r["donors"]) - TRAINED_DONORS) for r in usable])
far = dd > DMAX
tier = np.where(untrained, "D", np.where(far, "C", "A"))
tox = np.array([r["toxic"] == "1" for r in usable])

# Hydrogen gate. On the diagonal Zn-N2C2 site H binds to a ring carbon at
# -0.40 eV and to the metal at +1.23 eV, so the metal is not the hydrogen site.
# The margin follows from the closed d shell (no partially occupied d states to
# form an M-H bond), the same reason the ligand-field stabilisation vanishes,
# so the gate is carried by sigma(M). A d8 or d9 metal fails it.
her_gate = np.array([r["sigma_M"] == "1" for r in usable])

# only tier A carries a validated interval, so only tier A can pass
# Uphill, then small. Ranking on |pred| puts a predicted -0.2 above a predicted
# +0.08 and calls it better, which is the same error as labelling on |dGstep|.
act = ((tier == "A") & (prob >= 0.5) & (pred > 0)
       & (pred + half <= A.thr + qhat * EPS))
passing = act & her_gate

known = {(r["metal"], r["donors"]): v for r, v in zip(TR, y)}
with open(A.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["metal", "donors", "sigma_M", "toxic", "D_arr", "eta_star",
                "dGstep_pred", "half_width", "d_domain", "tier", "p_good",
                "dGstep_dft", "step_status", "screen_pass"])
    for i, r in enumerate(usable):
        v = known.get((r["metal"], r["donors"]))
        w.writerow([r["metal"], r["donors"], r["sigma_M"], r["toxic"],
                    r["D_arr"],
                    f"{float(r['D_arr']) * float(r['sigma_M']):.3f}",
                    f"{pred[i]:.4f}",
                    "" if tier[i] != "A" else f"{half[i]:.4f}",
                    f"{dd[i]:.3f}", tier[i],
                    "" if tier[i] == "D" else f"{prob[i]:.3f}",
                    "" if v is None else f"{v:.4f}",
                    r.get("step_status", ""), int(passing[i])])

print(f"\n{'=' * 78}\nthe screen over {len(usable)} candidates\n{'=' * 78}")
NAME = {"A": "A  scored, interval validated",
        "C": "C  scored, beyond validated range",
        "D": "D  UNSCORED, donor never trained"}
print(f"  {'tier':34s}{'n':>7s}{'active':>8s}{'+H gate':>9s}{'+non-toxic':>12s}")
for t in "ACD":
    s = tier == t
    print(f"  {NAME[t]:34s}{int(s.sum()):7d}{int((s & act).sum()):8d}"
          f"{int((s & passing).sum()):9d}{int((s & passing & ~tox).sum()):12d}")
print(f"  {'total':34s}{len(usable):7d}{int(act.sum()):8d}"
      f"{int(passing.sum()):9d}{int((passing & ~tox).sum()):12d}")
print(f"\n  the hydrogen gate removes {int((act & ~her_gate).sum())} of the "
      f"{int(act.sum())} active candidates")
import collections
c = collections.Counter(usable[i]["metal"] for i in np.where(act & ~her_gate)[0])
print(f"  removed, by metal: {dict(c.most_common(6))}")

for key, ttl in [(-prob, "p_good"), (np.abs(pred), "predicted |dGstep|")]:
    o = np.argsort(key)
    print(f"\ntop {A.top} by {ttl}, tier A and non-toxic")
    print(f"  {'#':>3s}  {'site':13s}{'p':>6s}{'dGstep':>9s}{'+-':>7s}   dft")
    k = 0
    for i in o:
        if tox[i] or tier[i] != "A" or not her_gate[i]:
            continue
        k += 1
        if k > A.top:
            break
        r = usable[i]
        v = known.get((r["metal"], r["donors"]))
        print(f"  {k:3d}  {r['metal'] + '-' + r['donors']:13s}{prob[i]:6.2f}"
              f"{pred[i]:9.3f}{half[i]:7.3f}   "
              f"{'' if v is None else f'{v:+.3f}'}")
print(f"\nwritten to {A.out}")
