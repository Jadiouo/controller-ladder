"""Recompute the numbers of spike20 from the per-episode outcomes in results/spike20/episodes.csv.gz and compare each with the shipped files. No simulation, numpy only.

usage (from the repository root): python experiments/spike20/table_from_episodes.py

Checked against:
  results/spike20/summary.json                          the five pre-specified tests, the gate, the decision labels, levels and descriptive contrasts
  paper/support/stats/spike20_posthoc/*.json            post hoc numbers (posthoc, pool_size, replan_seeds, rollout_matched)
Bootstrap: analyze20.Boot (20000 paired resamples over episodes, rng 20). Prints one line per quantity, OK or MISMATCH; exit status 1 if anything differs.
Columns of the CSV: 'seed'; one column per key of analyze20.episode_vectors (0/1 success of the selected candidate; F.H1 and F.H3 are means of several picks);
'<key>@8' the same rule restricted to the eight candidates of the first planning; 'replan.<pool>.<j>' success of the best candidate of further planning j (1-3).
Not recomputed here (they need the raw per-episode records): CPU times and the shares of unstable scoring cells."""
import csv, gzip, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import analyze20 as A
RES = os.path.join(ROOT, 'results'); PH = os.path.join(ROOT, 'paper', 'support', 'stats', 'spike20_posthoc')
TOL = 1e-9
COUNT = dict(ok=0, bad=0)


def load(path):
    with gzip.open(path, 'rt', newline='') as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    return {k: np.array([float(r[i]) for r in body]) for i, k in enumerate(head)}


def js(*p):
    return json.load(open(os.path.join(*p)))


def same(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in b)
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, bool) or isinstance(b, str) or b is None:
        return a == b
    return abs(float(a) - float(b)) <= TOL


def show(v):
    if isinstance(v, dict) and 'est' in v:
        iv = [f"{int(q)} % [{v[lo]:+.2f}, {v[hi]:+.2f}]" for q, lo, hi in ((95, 'p025', 'p975'), (99, 'p005', 'p995')) if lo in v]
        return f"{v['est']:+.2f}  " + '  '.join(iv)
    if isinstance(v, float):
        return f'{v:.3f}'
    s = json.dumps(v)
    return s if len(s) <= 90 else s[:87] + '...'


def check(name, got, ref):
    ok = same(got, ref)
    COUNT['ok' if ok else 'bad'] += 1
    print(f"{'OK      ' if ok else 'MISMATCH'} {name:58s} {show(got)}" + ('' if ok else f'   shipped: {show(ref)}'))


def main():
    C = load(os.path.join(RES, 'spike20', 'episodes.csv.gz'))
    seed = C.pop('seed'); n = len(seed)
    O = {k: v for k, v in C.items() if not (k.endswith('@8') or k.startswith('replan.'))}
    S = js(RES, 'spike20', 'summary.json')
    boot = A.Boot(n)

    print(f'== results/spike20/summary.json ({n} episodes)')
    data = dict(n_planned=n, n_valid=n, n_excluded=0, complete=True)
    check('data.n_valid', n, S['data']['n_valid'])
    st = {k: boot.stat(x) for k, x in A.primary_vectors(O).items()}
    check('number of test statistics', len(st), len(S['stats']))
    for k in S['stats']:
        check(f'stats.{k}', st[k], S['stats'][k])
    dec = A.decide(st, data)
    for k in S['decision']:
        check(f'decision.{k}', dec[k], S['decision'][k])
    desc = A.descriptive(O, boot)
    check('number of descriptive entries', len(desc), len(S['descriptive']))
    for k, v in S['descriptive'].items():
        if k == 'levels_pp':
            for kk, vv in v.items():
                check(f'level.{kk}', desc[k][kk], vv)
        else:
            check(f'descriptive.{k}', desc[k], v)

    print('== paper/support/stats/spike20_posthoc/pool_size.json (post hoc: 8 or 11 candidates)')
    P = js(PH, 'pool_size.json')
    col = lambda name, k: C[name if k == 11 else name + '@8']
    for mode in ('fine', 'coarse'):
        for k in (8, 11):
            fS, fM = col(f'F.S|{mode}', k), col(f'F.M|{mode}|hit06', k)
            lS, lM = col(f'L.S|{mode}', k), col(f'L.M|{mode}|hit06', k)
            for nm, x in (('E', fM - lS), ('scoring_F', fM - fS), ('scoring_L', lM - lS), ('est_S', lS - fS)):
                check(f'pool_size {mode}.{k}.{nm}', boot.stat(x), P[f'{mode}.{k}.{nm}'])
            for nm, x in (('F.S', fS), ('F.M', fM), ('L.S', lS), ('L.M', lM)):
                check(f'pool_size {mode}.{k}.level.{nm}', float(100 * x.mean()), P[f'{mode}.{k}.level.{nm}'])
    check('pool_size fine.8.TS_minus_FS', boot.stat(C['T.S|fine'] - C['F.S|fine@8']), P['fine.8.TS_minus_FS'])
    check('pool_size fine.8.level.T.S', float(100 * C['T.S|fine'].mean()), P['fine.8.level.T.S'])

    print('== paper/support/stats/spike20_posthoc/rollout_matched.json (post hoc: four rollouts per candidate on both sides)')
    R = js(PH, 'rollout_matched.json')
    stat = lambda x: {k: float(v) for k, v in boot.stat(x).items() if k in ('est', 'p025', 'p975', 'p005', 'p995')}
    E = {}
    for k in (11, 8):
        fm, lnp, ls = col('F.M|fine|hit06', k), col('L.NP|fine|hit06', k), col('L.S|fine', k)
        for nm, x in (('level.F.M', fm), ('level.L.NP', lnp), ('level.L.S', ls)):
            check(f'rollout_matched c{k}.{nm}', float(100 * x.mean()), R[f'c{k}'][nm])
        check(f'rollout_matched c{k}.FM_minus_LNP', stat(fm - lnp), R[f'c{k}']['FM_minus_LNP'])
        check(f'rollout_matched c{k}.E', stat(fm - ls), R[f'c{k}']['E'])
        E[k] = fm - ls
    check('rollout_matched E11_minus_E8', stat(E[11] - E[8]), R['E11_minus_E8'])
    ts, tm, tnp = C['T.S|fine'], C['T.M|fine|hit06'], C['T.NP|fine|hit06']
    for nm, x in (('level.T.S', ts), ('level.T.M', tm), ('level.T.NP', tnp)):
        check(f'rollout_matched T.{nm}', float(100 * x.mean()), R['T'][nm])
    check('rollout_matched T.TNP_minus_TM', stat(tnp - tm), R['T']['TNP_minus_TM'])

    print('== paper/support/stats/spike20_posthoc/replan_seeds.json (post hoc: further plannings)')
    Q = js(PH, 'replan_seeds.json')
    for pool, first in (('F', 'FS'), ('L', 'LS')):
        a = 100 * np.stack([C[first]] + [C[f'replan.{pool}.{j}'] for j in (1, 2, 3)], axis=1)
        got = {'rate_first': float(round(a[:, 0].mean(), 2)), 'rate_further': [float(round(x, 2)) for x in a[:, 1:].mean(0)],
               'flip_vs_first': [float(round(100 * (a[:, j] != a[:, 0]).mean(), 1)) for j in (1, 2, 3)]}
        for k, v in got.items():
            check(f'replan_seeds {pool}.{k}', v, Q[pool][k])

    print('== paper/support/stats/spike20_posthoc/posthoc.json (post hoc)')
    H = js(PH, 'posthoc.json')
    V = {}
    for mode, agg in (('fine', 'hit06'), ('fine', 'hit08'), ('fine', 'mean'), ('coarse', 'hit06'), ('fcr', 'hit06')):
        for p in A.POOLS:
            for c in A.SRC:
                V[f'D.{c}.{p}@{mode}|{agg}'] = A.gain(O, p, c, mode, agg) - 0.5 * A.gain(O, p, 'M', mode, agg)
    q = A.quantities(O)
    fS, fM, lS, lM = O['F.S|fine'], O['F.M|fine|hit06'], O['L.S|fine'], O['L.M|fine|hit06']
    V.update({'cell.F.S': fS, 'cell.F.M': fM, 'cell.L.S': lS, 'cell.L.M': lM, 'estimator_single_model': lS - fS, 'estimator_multi_model': lM - fM,
              'estimator_main': 0.5 * ((lS - fS) + (lM - fM)), 'scoring_main': 0.5 * ((fM - fS) + (lM - lS)), 'TS_minus_FS': O['T.S|fine'] - fS})
    for c in A.SRC:
        V[f'{c}_minus_M'] = q[f'cbar.{c}'] - q['Mbar']
    V.update({'FM8_minus_LS@coarse8': O['FM8'] - O['LS'], 'FM_minus_LS_old_link': O['FM'] - O['LS'], 'FM8_minus_FS': O['FM8'] - O['FS'], 'E_F_max': O['F.M|fine|max'] - lS})
    check('posthoc number of statistics', len(V), len(H['stats']))
    for k, v in H['stats'].items():
        check(f'posthoc {k}', boot.stat(V[k]), v)
    # the planner-seed block of posthoc.json is a spike19 check with its own generator (rng 0)
    D = load(os.path.join(RES, 'spike19', 'episodes.csv.gz'))
    I = np.random.default_rng(0).integers(0, len(D['seed']), (20000, len(D['seed'])))
    ci95 = lambda x: [float(x.mean() * 100), float(np.percentile(x[I].mean(1) * 100, 2.5)), float(np.percentile(x[I].mean(1) * 100, 97.5))]
    got = dict(LS_minus_FS_seed1=ci95(D['LS'] - D['FS']), LS_minus_FS_seed2=ci95(D['LSps2'] - D['FSps2']),
               LS_minus_FS_mean_of_seeds=ci95(0.5 * (D['LS'] + D['LSps2'] - D['FS'] - D['FSps2'])))
    for k, v in got.items():
        check(f'posthoc spike19_planner_seed.{k}', v, H['spike19_planner_seed'][k])

    print(f"\n{COUNT['ok']} OK, {COUNT['bad']} MISMATCH")
    return 1 if COUNT['bad'] else 0


if __name__ == '__main__':
    sys.exit(main())
