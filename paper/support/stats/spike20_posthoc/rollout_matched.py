"""Post hoc, with the locked selection rule (analyze20.AN.argsel) and the locked bootstrap (analyze20.Boot, rng 20):
F.M - L.NP (both four rollouts per candidate) with 11 and with the first 8 candidates; E(11) - E(8); T.NP - T.M (true parameters, 8 candidates).
Writes rollout_matched.json and rollout_matched.txt.
This script reads the raw per-episode pickles, which are not part of this repository; experiments/spike20/table_from_episodes.py recomputes and checks the same numbers from results/spike20/episodes.csv.gz."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'spike20'))
import analyze20 as A
recs, excl, _ = A.load_formal(); n = len(recs); B = A.Boot(n)
def sel(r, name, agg, k):
    c = r['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0)[:k]; ids = np.asarray(c['pool'])[:k]
    j, _ = A.AN.argsel(S, agg); return float(r['succ'][int(ids[j])])
def v(name, agg, k): return np.array([sel(r, name, agg, k) for r in recs])
def st(x): s = B.stat(x); return {k: float(s[k]) for k in ('est', 'p025', 'p975', 'p005', 'p995')}
out = {'n': n, 'rng': 20}; E = {}
for k in (11, 8):
    FM, LNP, LS = v('F.M|fine', 'hit06', k), v('L.NP|fine', 'hit06', k), v('L.S|fine', 'cen', k)
    out[f'c{k}'] = {'level.F.M': 100 * FM.mean(), 'level.L.NP': 100 * LNP.mean(), 'level.L.S': 100 * LS.mean(), 'FM_minus_LNP': st(FM - LNP), 'E': st(FM - LS)}
    E[k] = FM - LS
out['E11_minus_E8'] = st(E[11] - E[8])
TS, TM, TNP = v('T.S|fine', 'cen', 8), v('T.M|fine', 'hit06', 8), v('T.NP|fine', 'hit06', 8)
out['T'] = {'level.T.S': 100 * TS.mean(), 'level.T.M': 100 * TM.mean(), 'level.T.NP': 100 * TNP.mean(), 'TNP_minus_TM': st(TNP - TM)}
p = pathlib.Path(__file__).parent
txt = json.dumps(out, indent=1); (p / 'rollout_matched.json').write_text(txt); (p / 'rollout_matched.txt').write_text(txt + '\n'); print(txt)
