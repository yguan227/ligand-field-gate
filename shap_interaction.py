# -*- coding: utf-8 -*-
"""
Main-effect and interaction decomposition of the descriptors (Tree SHAP).

Tree SHAP gives exact interaction values for a single tree ensemble, so the
decomposition is computed on one XGBoost model fitted to the 70 traceable
sites (14 metals, C/N donors). For each descriptor:

    main effect    the diagonal term, what it contributes acting alone
    interaction    the sum over the off-diagonal terms, what it contributes
                   only together with another descriptor

Both are mean absolute values over the sites, in eV. The partners of the
arrangement descriptor D_arr are listed separately.

    python shap_interaction.py            print
    python shap_interaction.py --csv      also write outputs/shap_*.csv

ASCII only. LF endings.
"""
import argparse
import csv
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "element_features.csv")
OUTDIR = os.path.join(ROOT, "outputs")

ap = argparse.ArgumentParser()
ap.add_argument("--csv", action="store_true")
ap.add_argument("--mix-protocols", action="store_true")
ap.add_argument("--no-domain-filter", action="store_true")
# Hg was computed after the model figures were fixed and the paper reports
# 14 metals, so it is left out by default. W is always left out (data_flag).
ap.add_argument("--exclude-metal", default="Hg", help="comma separated")
A = ap.parse_args()

num = lambda x: float(x) if x not in ("", None) else None
DB = list(csv.DictReader(open(os.path.join(ROOT, "data", "full_database.csv"),
                              encoding="utf-8-sig")))
EL = {r["symbol"]: r for r in csv.DictReader(open(CACHE, encoding="utf-8-sig"))}

EFEAT = ["covalent_radius_pyykko", "atomic_radius", "dipole_polarizability",
         "ionenergies_1", "nvalence", "en_pauling", "en_allen",
         "heat_of_formation"]
DFEAT = ["d_count", "lfse", "D_arr", "n_hetero", "chi_donor", "r_donor"]
PRETTY = {"covalent_radius_pyykko": "r_cov (metal)",
          "atomic_radius": "r_atomic (metal)",
          "dipole_polarizability": "polarisability",
          "ionenergies_1": "IE1 (metal)", "nvalence": "n_valence",
          "en_pauling": "chi_Pauling", "en_allen": "chi_Allen",
          "heat_of_formation": "H_formation", "d_count": "d count",
          "lfse": "LFSE (sq-planar)", "D_arr": "D_arr (arrangement)",
          "n_hetero": "n heteroatoms", "chi_donor": "chi_donor",
          "r_donor": "r_donor", "eta_star": "eta* = D_arr x sigma(M)",
          "cavity_fit": "cavity fit"}
NAMES = EFEAT + DFEAT + ["eta_star", "cavity_fit"]


def feat(r):
    e = [float(EL[r["metal"]].get(f) or np.nan) for f in EFEAT]
    d = [float(r[c]) for c in DFEAT]
    eta = float(r["D_arr"]) * float(r["sigma_M"])
    fit = float(EL[r["metal"]]["covalent_radius_pyykko"]) / 100.0 \
        + float(r["r_donor"]) - 2.10
    return e + d + [eta, fit]


rows = []
for r in DB:
    if r["metal"] not in EL:
        continue
    v = num(r["dGstep_pub"])
    if v is None or abs(v) > 1.5 or r["metal"] == "W":
        continue
    if not A.no_domain_filter and r["in_domain"] != "1":
        continue
    rows.append(r)
if A.mix_protocols:
    for r in DB:
        if r["metal"] in EL and num(r["dGstep_asym"]) is not None \
                and num(r["dGstep_pub"]) is None:
            rows.append(r)

X = np.array([feat(r) for r in rows], float)
X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
y = np.array([num(r["dGstep_pub"]) if num(r["dGstep_pub"]) is not None
              else num(r["dGstep_asym"]) for r in rows])
_ex = {m.strip() for m in A.exclude_metal.split(",") if m.strip()}
if _ex:
    keep = [i for i, r in enumerate(rows) if r["metal"] not in _ex]
    rows = [rows[i] for i in keep]
    X, y = X[keep], y[keep]
    print(f"  excluding {sorted(_ex)}")
print(f"{len(y)} sites, {len(set(r['metal'] for r in rows))} metals, "
      f"{X.shape[1]} descriptors")

import shap
from xgboost import XGBRegressor

model = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03,
                     subsample=0.9, colsample_bytree=0.9, random_state=0,
                     verbosity=0).fit(X, y)
IV = shap.TreeExplainer(model).shap_interaction_values(X)   # n x p x p
main = np.abs(np.array([IV[:, i, i] for i in range(X.shape[1])])).mean(1)
inter = np.array([np.abs(np.delete(IV[:, i, :], i, axis=1)).sum(1).mean()
                  for i in range(X.shape[1])])

order = np.argsort(-(inter / np.maximum(main, 1e-9)))
print(f"\n  {'descriptor':26s}{'alone':>9s}{'interact':>10s}{'ratio':>8s}")
OUT = []
for i in order:
    ratio = inter[i] / max(main[i], 1e-9)
    OUT.append((PRETTY[NAMES[i]], main[i], inter[i], ratio))
    print(f"  {PRETTY[NAMES[i]]:26s}{main[i]:9.4f}{inter[i]:10.4f}{ratio:8.2f}")

# the partners of the arrangement descriptor
j = NAMES.index("D_arr")
part = np.abs(IV[:, j, :]).mean(0)
pj = np.argsort(-part)
PART = [(PRETTY[NAMES[i]], part[i]) for i in pj if i != j][:8]
print(f"\n  partners of D_arr:")
for n, v in PART:
    print(f"    {n:26s}{v:8.4f}")

if A.csv:
    p1 = os.path.join(OUTDIR, "shap_interaction.csv")
    with open(p1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "main_effect_eV", "interaction_total_eV",
                    "ratio"])
        for n, m_, i_, r_ in OUT:
            w.writerow([n, f"{m_:.4f}", f"{i_:.4f}", f"{r_:.2f}"])
    p2 = os.path.join(OUTDIR, "shap_darr_partners.csv")
    with open(p2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["partner", "interaction_eV"])
        for n, v in PART:
            w.writerow([n, f"{v:.4f}"])
    print(f"\nwrote {p1}\nwrote {p2}")
