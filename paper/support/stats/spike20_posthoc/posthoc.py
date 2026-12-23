#!/usr/bin/env python3
"""Post hoc, descriptive numbers of the spike20 formal run (2000 fresh episodes) that are in no other result file.

None of these is one of the five pre-specified tests. Output: posthoc.json (next to this file) and a printout.
Extraction rules: spike20/analyze20.py (episode_vectors, quantities). Bootstrap: spike20/analyze20.Boot, the one of
the formal analysis (20000 resamples, rng 20, percentile, paired, one shared resample index). The script first
checks that it reproduces summary.json.

This script reads the raw per-episode pickles, which are not part of this repository. The same numbers are recomputed
from results/spike20/episodes.csv.gz and results/spike19/episodes.csv.gz by experiments/spike20/table_from_episodes.py.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '../../../..'))
sys.path.insert(0, os.path.join(ROOT, 'spike20'))
import analyze20 as A20          # noqa: E402

SUM = json.load(open(os.path.join(ROOT, 'results/spike20/summary.json')))
files = sorted(glob.glob(os.path.join(ROOT, '.scratch/s20/ep_formal/formal_*.pkl')))
assert len(files) == SUM['data']['n_valid'] == 2000, len(files)
rows, cpu = [], []
for f in files:                                     # one record in memory at a time
    with open(f, 'rb') as fh:
        r = pickle.load(fh)
    rows.append(A20.episode_vectors(r))
    cpu.append(r['cpu'])
O = {k: np.array([x[k] for x in rows], float) for k in set.intersection(*[set(x) for x in rows])}
n = len(rows)


def quantities():
    """name -> per-episode vector (success 0/1 or difference of successes)"""
    v = {}
    # 1. per-pool D = (gain of rule c) - (gain of M) / 2, within one pool
    for mode, agg in (('fine', 'hit06'), ('fine', 'hit08'), ('fine', 'mean'), ('coarse', 'hit06'), ('fcr', 'hit06')):
        tag = f'{mode}|{agg}'
        for p in A20.POOLS:
            for c in A20.SRC:
                v[f'D.{c}.{p}@{tag}'] = A20.gain(O, p, c, mode, agg) - 0.5 * A20.gain(O, p, 'M', mode, agg)
    q = A20.quantities(O)
    fS, fM, lS, lM = O['F.S|fine'], O['F.M|fine|hit06'], O['L.S|fine'], O['L.M|fine|hit06']
    # 2. the four cells and the single changes
    v.update({'cell.F.S': fS, 'cell.F.M': fM, 'cell.L.S': lS, 'cell.L.M': lM})
    v['estimator_single_model'] = lS - fS
    v['estimator_multi_model'] = lM - fM
    v['estimator_main'] = 0.5 * ((lS - fS) + (lM - fM))
    v['scoring_main'] = 0.5 * ((fM - fS) + (lM - lS))
    # 3. true parameters as the single model against the fitted single model
    v['TS_minus_FS'] = O['T.S|fine'] - fS
    # 4. restricted rules against the full multi-model rule (mean of the pools)
    for c in A20.SRC:
        v[f'{c}_minus_M'] = q[f'cbar.{c}'] - q['Mbar']
    # 5. original 8-candidate, one-planning methods and the old FM-LS link on the new episodes
    v['FM8_minus_LS@coarse8'] = O['FM8'] - O['LS']
    v['FM_minus_LS_old_link'] = O['FM'] - O['LS']
    v['FM8_minus_FS'] = O['FM8'] - O['FS']
    # 6. worst-case aggregation on the fitted side of E
    v['E_F_max'] = O['F.M|fine|max'] - lS
    return v


boot = A20.Boot(n)

# the formal bootstrap must reproduce the formal result before anything new is computed with these vectors
base = A20.quantities(O)
for name, vec, ref in [('G', base['Mbar'], SUM['stats']['G']), ('E', base['E'], SUM['stats']['E']),
                       ('gain_M.F', base['gain_M.F'], SUM['descriptive']['gain_M.F@fine']),
                       ('gain_NP.L', base['gain_NP.L'], SUM['descriptive']['gain_NP.L@fine'])]:
    got = boot.stat(vec)
    assert all(abs(got[k] - ref[k]) < 1e-9 for k in ref), (name, got, ref)
print('check: analyze20.Boot (rng 20) reproduces summary.json G, E, gain_M.F, gain_NP.L')

V = quantities()
out = dict(meta=dict(n=n, B=20000, rng=20, unit='pp', status='post hoc, descriptive',
                     source='.scratch/s20/ep_formal/formal_*.pkl'))
out['stats'] = {k: boot.stat(x) for k, x in V.items()}

keys = ('fit', 'nets', 'stage1_centres', 'plan_members_R0', 'plan_members_L', 'plan_x4_R0', 'plan_x4_L', 'plan_score_total', 'exec', 'total')
out['cpu_mean_s'] = {k: float(np.mean([c[k] for c in cpu])) for k in keys}

# 7. spike19 confirmation run, second planner seed (rng 0)
old = sorted(glob.glob(os.path.join(ROOT, '.scratch/s19/ep/new_71*.pkl')))
assert len(old) == 800, len(old)
X = {k: [] for k in ('FS', 'LS', 'FSps2', 'LSps2')}
for f in old:
    with open(f, 'rb') as fh:
        d = pickle.load(fh)
    for k in X:
        c = d['conds'][k]
        X[k].append(d['succ'][c['pool'][int(np.argmin(c['S'][:, 0]))]])
X = {k: np.array(x, float) for k, x in X.items()}
I = np.random.default_rng(0).integers(0, len(old), (20000, len(old)))


def ci95(x):
    b = x[I].mean(1) * 100
    return [float(x.mean() * 100), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


out['spike19_planner_seed'] = dict(
    LS_minus_FS_seed1=ci95(X['LS'] - X['FS']), LS_minus_FS_seed2=ci95(X['LSps2'] - X['FSps2']),
    LS_minus_FS_mean_of_seeds=ci95(0.5 * (X['LS'] + X['LSps2'] - X['FS'] - X['FSps2'])))

json.dump(out, open(os.path.join(HERE, 'posthoc.json'), 'w'), indent=1)
for k, t in out['stats'].items():
    print(f"{k:28s} {t['est']:+7.3f}  99% [{t['p005']:+.3f}, {t['p995']:+.3f}]  95% [{t['p025']:+.3f}, {t['p975']:+.3f}]")
print(json.dumps(out['cpu_mean_s']))
print(json.dumps(out['spike19_planner_seed']))
