# -*- coding: utf-8 -*-
"""
The screening library: every (metal, four-donor arrangement) candidate with
its descriptors and the two tabulated gates.

    library   42 metals x 231 symmetry-distinct arrangements of B, C, N, O, P
              and S on the four coordinating positions (C4v) = 9,702 rows
    D_arr     rhombic (quadrupolar) arrangement descriptor,
              |(w0 + w2) - (w1 + w3)| with w the donor Pauling
              electronegativity; positions 0, 2 and 1, 3 are the trans pairs
    sigma(M)  the metal gate, tabulated: 1 for a d10 divalent metal without a
              stereochemically active lone pair (zero square-planar ligand-
              field stabilisation), 0 otherwise. In this library that is
              exactly group 12 (Zn, Cd, Hg).
    eta*      D_arr x sigma(M)

A random-forest classifier trained on the published C/N step energies
(data/dgstep_published_cn.csv) adds p_worth, the probability that
|dGstep| <= 0.30 eV. Candidates with a donor other than C or N lie outside the
training chemistry and carry in_domain = 0.

The criterion funnel is printed at the end: sigma(M), the C/N donor subset,
maximal D_arr, then the computed step energies from data/full_database.csv.

    python build_screening_database.py          print
    python build_screening_database.py --csv    write outputs/screening_database.csv

ASCII only. LF endings.
"""
import argparse
import csv
import itertools
import math
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(ROOT, "data", "dgstep_published_cn.csv")
CACHE = os.path.join(ROOT, "data", "element_features.csv")
OUTDIR = os.path.join(ROOT, "outputs")
CFG = {"N1C3": ("N", "C", "C", "C"), "N2C2_diag": ("N", "C", "N", "C"),
       "N2C2_adj": ("N", "N", "C", "C"), "N3C1": ("N", "N", "N", "C"),
       "N4": ("N", "N", "N", "N")}
CHI = {"B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "P": 2.19, "S": 2.58}
RD = {"B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "P": 1.07, "S": 1.05}
SP_LFSE = {0: 0.00, 1: 0.51, 2: 1.02, 3: 1.45, 4: 1.96,
           5: 0.00, 6: 0.51, 7: 1.02, 8: 2.44, 9: 1.95, 10: 0.00}
DCOUNT = {"Sc": 1, "Ti": 2, "V": 3, "Cr": 4, "Mn": 5, "Fe": 6, "Co": 7,
          "Ni": 8, "Cu": 9, "Zn": 10, "Y": 1, "Zr": 2, "Nb": 3, "Mo": 4,
          "Tc": 5, "Ru": 6, "Rh": 7, "Pd": 8, "Ag": 9, "Cd": 10, "Hf": 2,
          "Ta": 3, "W": 4, "Re": 5, "Os": 6, "Ir": 7, "Pt": 8, "Au": 9,
          "Hg": 10, "Ga": 10, "In": 10, "Tl": 10, "Sn": 10, "Pb": 10,
          "Bi": 10, "Sb": 10, "Ge": 10, "Mg": 0, "Al": 0, "Ca": 0,
          # Sr and Ba on the same footing as Mg and Ca: s-block, divalent,
          # no d electrons, so the square-planar stabilisation is zero for the
          # trivial reason rather than the interesting one. The lanthanides in
          # element_features.csv are deliberately NOT here. Ce, Sm, Eu, Gd and
          # Er would each take a d count of zero and pass condition 1 on a
          # technicality, but the criterion is a statement about a d-orbital
          # ligand field and says nothing about an f shell, so applying it to
          # them would be reporting a verdict the theory has not earned.
          "Sr": 0, "Ba": 0}
GROUP12 = {"Zn", "Cd", "Hg"}
LONE_PAIR = {"Sn", "Sb", "Bi", "Pb", "Tl"}
TOXIC = {"Cd", "Hg", "Tl", "Pb", "Be", "As"}
PROPS = ["covalent_radius_pyykko", "atomic_radius", "dipole_polarizability",
         "ionenergies_1", "nvalence", "en_pauling", "en_allen",
         "heat_of_formation"]
NAMES = PROPS + ["d_count", "lfse", "D_arr", "n_N", "chi_donor", "r_donor"]
SYMOPS = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
          (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)]
TRAINED = {"C", "N"}
CLIP, THR = 1.5, 0.30

ap = argparse.ArgumentParser()
ap.add_argument("--threshold", type=float, default=THR)
ap.add_argument("--csv", action="store_true")
ap.add_argument("--out", default="screening_database.csv")
args = ap.parse_args()

EL = {r["symbol"]: r for r in csv.DictReader(open(CACHE, encoding="utf-8-sig"))}
canon = lambda c: min(tuple(c[i] for i in op) for op in SYMOPS)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def sigma(m):
    """the tabulated gate: nothing here needs a calculation"""
    d = DCOUNT.get(m)
    if d is None:
        return 0
    if m in LONE_PAIR:
        return 0                      # d10 s2, displaces itself
    if SP_LFSE[d] >= 1.0:
        return 0                      # the ligand field holds it flat
    return 1 if m in GROUP12 else 0    # divalent, filled shell, no lone pair


def darr(c):
    """rhombic moment, maximal for the trans arrangement"""
    return abs((CHI[c[0]] + CHI[c[2]]) - (CHI[c[1]] + CHI[c[3]]))


def features(m, c):
    return [num(EL[m].get(k, "")) for k in PROPS] + [
        float(DCOUNT[m]), SP_LFSE[DCOUNT[m]], darr(c),
        float(sum(1 for e in c if e == "N")),
        float(np.mean([CHI[e] for e in c])),
        float(np.mean([RD[e] for e in c]))]


# ---------------------------------------------------------------- train
# published step energies, five C/N environments per metal (W excluded,
# data_flag in full_database.csv); |dGstep| > CLIP is left out
tr = []
for r in csv.DictReader(open(TRAIN, encoding="utf-8-sig")):
    m, env, v = r["metal"], r["environment"], float(r["dGstep_eV"])
    if not np.isfinite(v) or abs(v) > CLIP or m not in DCOUNT or m not in EL:
        continue
    tr.append((m, env, abs(v)))

X = np.array([features(m, CFG[e]) for m, e, _ in tr], float)
MED = np.nanmedian(X, axis=0)
ix = np.where(np.isnan(X))
X[ix] = np.take(MED, ix[1])
Y = np.array([r[2] for r in tr])
G = np.array([r[0] for r in tr])
lab = (Y <= args.threshold).astype(int)
mk = lambda: RandomForestClassifier(400, max_depth=4, random_state=0,
                                    class_weight="balanced_subsample")

pred = np.empty_like(lab)
for m in sorted(set(G)):
    te, trn = G == m, G != m
    if len(set(lab[trn])) < 2:
        pred[te] = lab[trn][0]
        continue
    mu, sd = X[trn].mean(0), X[trn].std(0) + 1e-9
    pred[te] = mk().fit((X[trn] - mu) / sd, lab[trn]).predict((X[te] - mu) / sd)
tp = ((pred == 1) & (lab == 1)).sum()
fp = ((pred == 1) & (lab == 0)).sum()
fn = ((pred == 0) & (lab == 1)).sum()

print("=" * 78)
print(f"gate 2 trained on {len(tr)} points, {len(set(G))} metals, "
      f"boundary |dGstep| <= {args.threshold} eV")
print(f"  leave-one-metal-out: accuracy {(pred == lab).mean():.2f}, "
      f"precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}"
      f"  (random precision {lab.mean():.2f})")

mu, sd = X.mean(0), X.std(0) + 1e-9
clf = mk().fit((X - mu) / sd, lab)
known = {(m, "".join(canon(CFG[e]))): v for m, e, v in tr}

# ---------------------------------------------------------------- the library
DONORS = ["B", "C", "N", "O", "P", "S"]
arrs = sorted({canon(c) for c in itertools.product(DONORS, repeat=4)})
metals = [m for m in DCOUNT if m in EL]
rows = []
for m in metals:
    for c in arrs:
        f = np.array(features(m, c), float)
        f[np.isnan(f)] = MED[np.isnan(f)]
        p = float(clf.predict_proba(((f - mu) / sd).reshape(1, -1))[0][
            list(clf.classes_).index(1)])
        s = sigma(m)
        ind = int(set(c) <= TRAINED)
        rows.append(dict(
            metal=m, donors="".join(c), in_domain=ind,
            sigma_M=s, gate1_pass=s,
            p_worth=round(p, 4), gate2_pass=int(p >= 0.5),
            both_gates=int(s == 1 and p >= 0.5),
            usable=int(s == 1 and p >= 0.5 and m not in TOXIC),
            d_count=DCOUNT[m], lfse=SP_LFSE[DCOUNT[m]],
            lone_pair=int(m in LONE_PAIR), toxic=int(m in TOXIC),
            D_arr=round(darr(c), 3),
            n_hetero=sum(1 for e in c if e != "C"),
            chi_donor=round(float(np.mean([CHI[e] for e in c])), 3),
            r_donor=round(float(np.mean([RD[e] for e in c])), 3),
            dGstep_known=known.get((m, "".join(c)), "")))

n = len(rows)
g1 = sum(r["gate1_pass"] for r in rows)
g2 = sum(r["gate2_pass"] for r in rows)
both = sum(r["both_gates"] for r in rows)
use = sum(r["usable"] for r in rows)
ind = sum(r["in_domain"] for r in rows)
print(f"\n  library {len(metals)} metals x {len(arrs)} arrangements = {n}")
print("=" * 78)
print(f"  {'stage':34s}{'kept':>8s}{'of total':>10s}")
print(f"  {'all candidates':34s}{n:8d}{'100.0%':>10s}")
print(f"  {'gate 1, sigma(M) = 1':34s}{g1:8d}{100 * g1 / n:9.1f}%")
print(f"  {'gate 2, P(worth) >= 0.5':34s}{g2:8d}{100 * g2 / n:9.1f}%")
print(f"  {'both gates':34s}{both:8d}{100 * both / n:9.1f}%")
print(f"  {'both gates and not toxic':34s}{use:8d}{100 * use / n:9.1f}%")
print(f"\n  in the trained carbon-nitrogen chemistry: {ind}"
      f"  ({100 * ind / n:.1f}%); the rest is extrapolation and is flagged")

sel = sorted([r for r in rows if r["both_gates"]],
             key=lambda r: (-r["p_worth"], -r["D_arr"]))
print(f"\n  through both gates, in domain first")
print(f"  {'metal':>6s}{'donors':>8s}{'sig':>5s}{'P':>7s}{'D_arr':>7s}"
      f"{'dom':>5s}{'tox':>5s}   known |dGstep|")
for r in sorted(sel, key=lambda r: (-r["in_domain"], -r["p_worth"]))[:15]:
    k = f"{r['dGstep_known']:.3f}" if r["dGstep_known"] != "" else ""
    print(f"  {r['metal']:>6s}{r['donors']:>8s}{r['sigma_M']:5d}"
          f"{r['p_worth']:7.2f}{r['D_arr']:7.2f}{r['in_domain']:5d}"
          f"{r['toxic']:5d}   {k}")

# ---------------------------------------------------------- criterion funnel
# the gates of the paper, in order. The computed step energies come from
# data/full_database.csv (production protocol); toxicity is applied last
# because it is an element property, not chemical evidence.
num_ = lambda x: float(x) if x not in ("", None) else None
DFT = {(r["metal"], r["donors"]): num_(r["dGstep_pub"])
       for r in csv.DictReader(open(os.path.join(ROOT, "data", "full_database.csv"),
                                    encoding="utf-8-sig"))}
f1 = [r for r in rows if r["sigma_M"] == 1]
f2 = [r for r in f1 if r["in_domain"] == 1]
dmax = max(r["D_arr"] for r in f2)
f3 = [r for r in f2 if r["D_arr"] == dmax]
f4 = [r for r in f3 if DFT.get((r["metal"], r["donors"])) is not None
      and 0.05 < DFT[(r["metal"], r["donors"])] <= THR]
f5 = [r for r in f4 if r["metal"] not in TOXIC]
print(f"\n  criterion funnel")
print(f"  {'all candidates':40s}{n:7d}")
print(f"  {'sigma(M) = 1':40s}{len(f1):7d}")
print(f"  {'C/N donors (validated chemistry)':40s}{len(f2):7d}")
print(f"  {'maximal D_arr (' + f'{dmax:.2f}' + ')':40s}{len(f3):7d}")
print(f"  {'computed, uphill and <= ' + f'{THR:.2f}' + ' eV':40s}{len(f4):7d}"
      f"   " + ", ".join(f"{r['metal']}-{r['donors']} "
                         f"{DFT[(r['metal'], r['donors'])]:.4f}" for r in f4))
print(f"  {'non-toxic':40s}{len(f5):7d}   "
      + ", ".join(f"{r['metal']}-{r['donors']}" for r in f5))

if args.csv:
    p = os.path.join(OUTDIR, args.out)
    cols = ["metal", "donors", "in_domain", "sigma_M", "gate1_pass", "p_worth",
            "gate2_pass", "both_gates", "usable", "d_count", "lfse",
            "lone_pair", "toxic", "D_arr", "n_hetero", "chi_donor", "r_donor",
            "dGstep_known"]
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (-r["usable"], -r["both_gates"],
                                                -r["in_domain"], -r["p_worth"])))
    print(f"\nwrote {args.out}  ({n} rows, {len(cols)} columns)")
