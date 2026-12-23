"""Descriptive post hoc contrasts on stored per-episode results. Runs no simulation.

Usage (from the repository root): python paper/support/stats/decompose_testd.py > paper/support/stats/decompose_testd.txt
Reads results/spike15e/testd_episodes.json (TEST-D, n=500) and, when present, the
stored HOLD per-candidate results in .scratch/ (not in the public repository).
"""
import json
import os
import pickle

import numpy as np

d = json.load(open("results/spike15e/testd_episodes.json"))
A = {k: np.array(d[k], dtype=float) for k in ["R0", "R1", "L_ens", "B", "C_ens", "R0_c11_centre_LAP"]}
idx = np.random.default_rng(0).integers(0, 500, (20000, 500))
M = {k: v[idx].mean(1) * 100 for k, v in A.items()}


def show(name, x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    print(f"{name}: [{lo:+.2f}, {hi:+.2f}]")


gap = M["R1"] - M["R0"]
pool = M["R0_c11_centre_LAP"] - M["R0"]
score = M["C_ens"] - M["R0_c11_centre_LAP"]
print("point", {k: round(float(v.mean() * 100), 1) for k, v in A.items()})
print(f"pool pp {100 * (A['R0_c11_centre_LAP'].mean() - A['R0'].mean()):+.1f}")
show("pool pp", pool)
print(f"score pp {100 * (A['C_ens'].mean() - A['R0_c11_centre_LAP'].mean()):+.1f}")
show("score pp", score)
show("pool frac x100", pool / gap * 100)
show("score frac x100", score / gap * 100)
show("rule on learned, B-L_ens", M["B"] - M["L_ens"])
show("rule without estimator vs estimator without rule, C_ens-L_ens", M["C_ens"] - M["L_ens"])
show("L_ens-R0", M["L_ens"] - M["R0"])
show("B-C_ens", M["B"] - M["C_ens"])
show("interaction (B-L_ens)-(C_ens-R0)", (M["B"] - M["L_ens"]) - (M["C_ens"] - M["R0"]))
show("R1-C_ens", M["R1"] - M["C_ens"])
for x, y in [("B", "C_ens"), ("C_ens", "R0")]:
    print(x, ">", y, int(((A[x] == 1) & (A[y] == 0)).sum()), y, ">", x, int(((A[x] == 0) & (A[y] == 1)).sum()))

for f in [".scratch/s15c/B_hold.pkl", ".scratch/s15d/D_LAP_hold.pkl"]:
    if not os.path.exists(f):
        continue
    r = pickle.load(open(f, "rb"))["res"]
    S = np.stack([np.asarray(x["succ"])[:11] for x in r]).astype(float)
    b = np.array([x["base"] for x in r])
    print(f, "n", len(r), "base", S[np.arange(len(r)), b].mean().round(3), "per-cand", S.mean(0).round(3))
    print(" random c8", S[:, :8].mean().round(3), "random c11", S.mean().round(3),
          "best c8", S[:, :8].max(1).mean().round(3), "best c11", S.max(1).mean().round(3),
          "corr", np.nanmean(np.corrcoef(S.T)[np.triu_indices(11, 1)]).round(3))


# ---------------------------------------------------------------------------
# Added later: shares of the lead with intervals,
# both decomposition orders, the interaction on other sets, ceilings by pool size and
# same-aggregator contrasts. Same rules: stored results only, no simulation, descriptive.
# ---------------------------------------------------------------------------
def pct(x, q=(2.5, 50, 97.5)):
    return np.round(np.percentile(x, q), 2).tolist()


print("--- shares of the lead B-R0 (TEST-D, paired bootstrap, seed 1, 20000 resamples) ---")
idx1 = np.random.default_rng(1).integers(0, 500, (20000, 500))
M1 = {k: v[idx1].mean(1) * 100 for k, v in A.items()}
lead = M1["B"] - M1["R0"]
print("share C_ens-R0 over B-R0 [2.5, 50, 97.5]", pct((M1["C_ens"] - M1["R0"]) / lead))
print("share B-L_ens over B-R0 (other order) [2.5, 50, 97.5]", pct((M1["B"] - M1["L_ens"]) / lead))
print("share B-C_ens over B-R0 [2.5, 50, 97.5]", pct((M1["B"] - M1["C_ens"]) / lead))
print("share L_ens-R0 over B-R0 [2.5, 50, 97.5]", pct((M1["L_ens"] - M1["R0"]) / lead))
print("interaction 90% CI (5, 95)", np.round(np.percentile((M1["B"] - M1["L_ens"]) - (M1["C_ens"] - M1["R0"]), [5, 95]), 1).tolist())

_AB = None
_SP = "spike15c/analyzeB.py"
if os.path.exists(_SP) and os.path.exists(".scratch/s15e/testd/B.pkl"):
    import importlib.util as _u
    _s = _u.spec_from_file_location("AB", _SP)
    _AB = _u.module_from_spec(_s)
    _s.loader.exec_module(_AB)


def _load(p):
    B = pickle.load(open(p, "rb"))
    r = B["res"]
    C = min(len(x["succ"]) for x in r)
    return dict(S=np.stack([x["S"][:C] for x in r]), succ=np.stack([x["succ"][:C] for x in r]).astype(float),
                base=np.array([x["base"] for x in r]), members=B["members"], seeds=np.array(B["seeds"]))


def _ci(x):
    b = x[np.random.default_rng(0).integers(0, len(x), (20000, len(x)))].mean(1) * 100
    return round(float(x.mean() * 100), 1), np.round(np.percentile(b, [2.5, 97.5]), 1).tolist()


if _AB is not None:
    for lab, fb, fl in [("HOLD", ".scratch/s15c/B_hold.pkl", ".scratch/s15d/D_LAP_hold.pkl"),
                        ("NEW704", ".scratch/s15d/B_new.pkl", ".scratch/s15d/D_LAP_new.pkl"),
                        ("TEST-D", ".scratch/s15e/testd/B.pkl", ".scratch/s15e/testd/LAP.pkl")]:
        if not (os.path.exists(fb) and os.path.exists(fl)):
            continue
        DB, DL = _load(fb), _load(fl)
        a = np.arange(len(DB["base"]))
        R0 = DL["succ"][a, DL["base"]]
        L = DB["succ"][a, DB["base"]]

        def v(D, *k):
            return _AB.vsucc(D, k)[0]
        B_, C_ = v(DB, "c11", "M3c", "max"), v(DL, "c11", "M3c", "hit06")
        print(f"--- {lab} (n={len(a)}) ---")
        print(" interaction (B-L)-(C-R0)", _ci((B_ - L) - (C_ - R0)),
              "shares C-R0 / B-L over B-R0", round(float((C_ - R0).mean() / (B_ - R0).mean()), 2),
              round(float((B_ - L).mean() / (B_ - R0).mean()), 2))
        P, C8 = v(DL, "c11", "center", "mean"), v(DL, "c8", "M3c", "hit06")
        print(" C-ens side, candidates first: cands %+.1f scoring %+.1f" % ((P - R0).mean() * 100, (C_ - P).mean() * 100),
              "; scoring first: scoring %+.1f cands %+.1f" % ((C8 - R0).mean() * 100, (C_ - C8).mean() * 100))
        print(" ceiling (best executed candidate) c8 B/C-ens %.3f %.3f ; c11 %.3f %.3f" % (
            DB["succ"][:, :8].max(1).mean(), DL["succ"][:, :8].max(1).mean(), DB["succ"].max(1).mean(), DL["succ"].max(1).mean()))
        if lab == "TEST-D":
            print(" independent-coin ceiling, 8 candidates at 0.5: %.4f" % (1 - 0.5 ** 8))
            print(" mean success of candidates 9-11, B / C-ens side:", np.round(DB["succ"][:, 8:].mean(0), 3).tolist(),
                  np.round(DL["succ"][:, 8:].mean(0), 3).tolist())
            pm = 1.0 - np.prod([1 - DB["succ"][:, j].mean() for j in range(11)])
            print(" independent ceiling, 11 candidates at their observed rates (B side): %.5f" % pm)
            for ag in _AB.AGGS:
                print(" same aggregator B-C-ens, 11 candidates, 4 plants:", ag, _ci(v(DB, "c11", "M3c", ag) - v(DL, "c11", "M3c", ag)))


# ---------------------------------------------------------------------------
# Added later. Stored results only, no simulation, post hoc and
# descriptive (not pre-specified). Needs the .scratch pickles (not in the public repository).
#
# (1) Spread and coverage of the plausible plants, log damping (parameter index 11).
#     Definition used in the paper: per episode, the sample standard deviation (ddof=1) over the three
#     member estimates; the reported spread is the root mean square of that per-episode SD over episodes
#     (pooled within-episode SD). It is on the same footing as the centre error, which is a root mean
#     square. The mean of the per-episode SDs is printed as well: it is smaller (0.058 / 0.450 on HOLD),
#     and the earlier hand calculation that gave 0.058 / 0.45 used that mean; both give a width ratio of
#     about 8 between the classical and the learned members. Coverage = share of episodes in which the true
#     value lies in [min, max] of the four plants (centre plus three members).
# (2) Gain from scoring under several plants (8 candidates, worst-case aggregator, centre plus 3 members
#     against the centre alone), on the B side and on the C-ens side.
# (3) Scoring consistency across the four plants (first 8 candidates).
# (4) Same-rule B minus C-ens grid over candidate pool, member set and aggregator.
# (5) Re-run differences of identical networks on HOLD (stored in results/spike14a/pipe_hold.json).
# ---------------------------------------------------------------------------
print("=== argument-rewrite additions: spread, coverage, scoring gain, consistency, grid, re-runs ===")


def _lg(x):
    return np.log(np.asarray(x, float)[..., 11])


_SETS = [("HOLD", ".scratch/s15c/raw_hold.pkl", [".scratch/s15c/est_hold_m%d.npy" % i for i in range(3)], ".scratch/s15d/cls_hold.pkl"),
         ("NEW704", ".scratch/s15d/raw_new.pkl", [".scratch/s15d/est_new_m%d.npy" % i for i in range(3)], ".scratch/s15d/cls_new.pkl"),
         ("TEST-D", ".scratch/s15e/testd/raw.pkl", [".scratch/s15e/testd/est_m%d.npy" % i for i in range(3)], ".scratch/s15e/testd/cls.pkl")]
print("--- (1) log-damping: centre error, member spread, coverage ---")
for lab, thf, estf, clsf in _SETS:
    if not (os.path.exists(thf) and os.path.exists(clsf) and all(os.path.exists(f) for f in estf)):
        continue
    TH = _lg(pickle.load(open(thf, "rb"))["TH"])
    E_ = np.stack([_lg(np.load(f)) for f in estf], 1)
    rs = pickle.load(open(clsf, "rb"))["res"]
    cen = np.array([np.log(r["center"][11]) for r in rs])
    lap = np.stack([np.log(np.asarray(r["lap"])[:3, 11]) for r in rs])
    for nm, C_, M_ in [("learned", E_.mean(1), E_), ("Laplace", cen, lap)]:
        err = float(np.sqrt(np.mean((C_ - TH) ** 2)))
        sd = M_.std(1, ddof=1)
        rms_sd, mean_sd = float(np.sqrt((sd ** 2).mean())), float(sd.mean())
        A4 = np.concatenate([C_[:, None], M_], 1)
        cov = float(((TH >= A4.min(1)) & (TH <= A4.max(1))).mean())
        print(f" {lab} {nm}: centre RMS error {err:.3f}, spread (RMS of per-episode SD, ddof=1) {rms_sd:.3f}, "
              f"mean of per-episode SD {mean_sd:.3f}, spread/error {rms_sd / err:.2f}, coverage by 4 plants {100 * cov:.1f}%, n={len(TH)}")
    print(f" {lab} width ratio Laplace/learned: RMS-SD %.1f, mean-SD %.1f" % (
        np.sqrt((lap.std(1, ddof=1) ** 2).mean()) / np.sqrt((E_.std(1, ddof=1) ** 2).mean()), lap.std(1, ddof=1).mean() / E_.std(1, ddof=1).mean()))

if _AB is not None:
    print("--- (2) scoring-only gain, 8 candidates, worst-case aggregator, centre+3 members vs centre alone ---")
    _D = {}
    for lab, fb, fl in [("TEST-D", ".scratch/s15e/testd/B.pkl", ".scratch/s15e/testd/LAP.pkl"),
                        ("HOLD", ".scratch/s15c/B_hold.pkl", ".scratch/s15d/D_LAP_hold.pkl"),
                        ("NEW704", ".scratch/s15d/B_new.pkl", ".scratch/s15d/D_LAP_new.pkl")]:
        if not (os.path.exists(fb) and os.path.exists(fl)):
            continue
        DB, DL = _load(fb), _load(fl)
        _D[lab] = (DB, DL)
        gB = _AB.vsucc(DB, ("c8", "M3c", "max"))[0] - _AB.vsucc(DB, ("c8", "center", "mean"))[0]
        gC = _AB.vsucc(DL, ("c8", "M3c", "max"))[0] - _AB.vsucc(DL, ("c8", "center", "mean"))[0]
        print(f" {lab} (n={len(gB)}): B side {_ci(gB)} ; C-ens side {_ci(gC)} ; difference of gains {_ci(gB - gC)}")

    print("--- (3) scoring consistency across the 4 plants, first 8 candidates ---")
    import warnings
    from scipy.stats import spearmanr
    warnings.simplefilter("ignore")

    for lab, (DB, DL) in _D.items():
        out = []
        for nm, D_ in [("learned", DB), ("Laplace", DL)]:
            S8 = D_["S"][:, :8, :4]
            sdm = float(np.median(S8.std(2, ddof=1)))
            rho, agr = [], []
            for e in range(len(S8)):
                for j in (1, 2, 3):
                    r_ = spearmanr(S8[e, :, 0], S8[e, :, j])[0]
                    if not np.isnan(r_):
                        rho.append(r_)
                    agr.append(((S8[e, :, 0] < 0.06) == (S8[e, :, j] < 0.06)).mean())
            out.append(f"{nm}: median over (episode, candidate) of SD across plants {sdm:.3f} m, mean Spearman centre-vs-member {np.mean(rho):.2f}, "
                       f"hit06 agreement centre-vs-member {100 * np.mean(agr):.1f}%")
        print(f" {lab}: " + " ; ".join(out))

    print("--- (4) same-rule B minus C-ens grid (paired, TEST-D; pool x members x aggregator) ---")
    if "TEST-D" in _D:
        DB, DL = _D["TEST-D"]
        for pool_ in ("c8", "c11"):
            print(f" {pool_} centre only (mean): B-C-ens {_ci(_AB.vsucc(DB, (pool_, 'center', 'mean'))[0] - _AB.vsucc(DL, (pool_, 'center', 'mean'))[0])}")
            for ag in _AB.AGGS:
                print(f" {pool_} centre+3 members, {ag}: B-C-ens {_ci(_AB.vsucc(DB, (pool_, 'M3c', ag))[0] - _AB.vsucc(DL, (pool_, 'M3c', ag))[0])}")

print("--- (5) re-runs of identical networks on HOLD (paired, 500 episodes) ---")
_pf = "results/spike14a/pipe_hold.json"
if os.path.exists(_pf):
    _p = json.load(open(_pf))
    _pairs = [(f"L-est-full network {k}: first run minus float-rounding re-run", f"lmlp1_13b_s{k}", f"lmlp1_s{k}") for k in range(3)]
    for nm, a, b in _pairs:
        xa, xb = np.array(_p[a]["success"], float), np.array(_p[b]["success"], float)
        print(f" {nm}: {_ci(xb - xa)}  flips {int(((xa == 1) & (xb == 0)).sum())}+{int(((xa == 0) & (xb == 1)).sum())}={int((xa != xb).sum())}/500")
if os.path.exists(".scratch/s15c/B_hold.pkl") and os.path.exists(_pf):
    _DBh = _load(".scratch/s15c/B_hold.pkl")
    _a = np.arange(len(_DBh["base"]))
    _x = _DBh["succ"][_a, _DBh["base"]]
    _y = np.array(_p["ens_dec4"]["success"], float)
    print(f" L-ens, earlier ens_dec4 run minus the stored B-pipeline base candidate: {_ci(_y - _x)}  flips {int((_x != _y).sum())}/500; means {_x.mean() * 100:.1f} {_y.mean() * 100:.1f}")
_xb, _xc = A["B"], A["C_ens"]
print(" TEST-D B vs C-ens: discordant %d/500, phi %.2f" % (int((_xb != _xc).sum()), float(np.corrcoef(_xb, _xc)[0, 1])))
print(" TEST-D C-ens vs R0 discordant %d, B vs R0 %d, L-ens vs R0 %d" % tuple(int((A[a] != A["R0"]).sum()) for a in ("C_ens", "B", "L_ens")))
