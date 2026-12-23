"""Recompute the numbers of spike19 from the per-episode values in results/spike19/episodes.csv.gz and compare each with the shipped files. No simulation, numpy only.

usage (from the repository root): python experiments/spike19/table_from_episodes.py

Checked against:
  results/spike19/summary.json                                        levels, the 2x2, the pre-specified tests (with Holm), the number-of-models curve, planner-seed noise
  paper/support/stats/spike19_matched/matched_confirmation.json       post hoc 2x2 with candidates and plannings matched
Bootstrap: analyze19.Boot (20000 paired resamples over episodes, rng 19). Prints one line per quantity, OK or MISMATCH; exit status 1 if anything differs.
Columns of the CSV: 'seed'; one column per selection rule as named in summary.json (0/1 success of the selected candidate; SH* are means over several held-out member sets);
'*.noflag' / '*.noclip' picks after removing candidates with a flagged / clipped scoring cell; 'm.*' the per-episode selection-optimism measure in metres.
Not recomputed here (they need the raw per-episode records): instability shares, candidate counts, CMA-ES rollout counts and CPU times."""
import csv, gzip, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import analyze19 as A
RES = os.path.join(ROOT, 'results', 'spike19'); MATCHED = os.path.join(ROOT, 'paper', 'support', 'stats', 'spike19_matched', 'matched_confirmation.json')
TOL = 1e-9
COUNT = dict(ok=0, bad=0)


def load(path):
    with gzip.open(path, 'rt', newline='') as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    return {k: np.array([float(r[i]) for r in body]) for i, k in enumerate(head)}


def same(a, b, tol):
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(same(a[k], b[k], tol) for k in b)
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(b, bool) or isinstance(b, str) or b is None:
        return a == b
    return abs(float(a) - float(b)) <= tol


def show(v):
    if isinstance(v, (list, tuple)) and len(v) == 3:
        d = 3 if max(abs(x) for x in v) < 1 else 2
        return f'{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]'
    if isinstance(v, float):
        return f'{v:.4f}'
    s = json.dumps(v)
    return s if len(s) <= 90 else s[:87] + '...'


def check(name, got, ref, tol=TOL):
    ok = same(got, ref, tol)
    COUNT['ok' if ok else 'bad'] += 1
    print(f"{'OK      ' if ok else 'MISMATCH'} {name:62s} {show(got)}" + ('' if ok else f'   shipped: {show(ref)}'))


def main():
    X = load(os.path.join(RES, 'episodes.csv.gz'))
    seed = X.pop('seed'); n = len(seed)
    J = json.load(open(os.path.join(RES, 'summary.json')))
    bt = A.Boot(n); M = A.MARGIN

    print(f'== results/spike19/summary.json ({n} episodes)')
    check('n_used', n, J['n_used'])
    for k, v in J['levels'].items():
        check(f'levels.{k}', bt.ci(X[k]), v)
    R_c = X['FM'] - X['FS']; R_l = X['LM'] - X['LS']; E_s = X['LS'] - X['FS']; E_m = X['LM'] - X['FM']
    two = dict(rule_on_fitted=R_c, rule_on_learned=R_l, estimator_without_rule=E_s, estimator_with_rule=E_m, rule_main=(R_c + R_l) / 2, estimator_main=(E_s + E_m) / 2, interaction=R_l - R_c,
               FM_minus_LS=X['FM'] - X['LS'], LM_minus_FM=E_m, sens_LMh_minus_FM=X['LMh'] - X['FM'], sens_FS_old_rule=X['FM'] - X['FSold'], sens_FS_old_estimator=X['LS'] - X['FSold'])
    for k, v in J['twobytwo'].items():
        check(f'twobytwo.{k}', bt.ci(two[k]), v)

    # selection optimism (H19a, H19b) and the specificity gate
    cR0, cR1 = X['m.curse_R0'], X['m.curse_R1']
    cur = dict(R0_excess_m=cR0, R0_gap_selected=X['m.gap_sel_R0'], R0_gap_average=X['m.gap_avg_R0'], R1_excess_m=cR1, R1_gap_selected=X['m.gap_sel_R1'], R1_gap_average=X['m.gap_avg_R1'])
    for k, v in J['curse'].items():
        check(f'curse.{k}', bt.ci(cur[k], 95, 1.0), v)
    sens = {'R0|FM.k3': 'm.curse_R0_FM.k3', 'R0|FM (k0)': 'm.curse_R0_FM.k0', 'R1|R1i1.k0 (learned-size, other draw)': 'm.curse_R1_R1i1.k0', 'R1|R1i2.k2 (Laplace-size)': 'm.curse_R1_R1i2.k2', 'R1|R1i2.k0 (Laplace-size)': 'm.curse_R1_R1i2.k0'}
    for k, v in J['curse_sens'].items():
        check(f'curse_sens.{k}', bt.ci(X[sens[k]], 95, 1.0), v)
    pv = {}
    ci_c0, ci_c1 = bt.ci(cR0, 95, 1.0), bt.ci(cR1, 95, 1.0); pv['H19a'] = bt.p_le(cR0, M['curse_R0'], 1.0); pv['H19b'] = bt.p_le(cR1, M['curse_R1'], 1.0)
    eh = X['m.curse_heldout']; ci_spec = bt.ci(cR0 - eh, 95, 1.0); spec_ok = ci_spec[1] > M['spec']
    spec = J['curse_specific']
    check('curse_specific.excess_heldout_selected', bt.ci(eh, 95, 1.0), spec['excess_heldout_selected'])
    check('curse_specific.specificity', ci_spec, spec['specificity'])
    check('curse_specific.gate_met', bool(spec_ok), spec['gate_met'])

    # H19c, H19h
    G_FM8 = X['FM8'] - X['FS']; G1 = X['SH1'] - X['FS']; G3 = X['SH3'] - X['FS']; Dp = X['SH1'] - M['share'] * X['FM8'] - (1 - M['share']) * X['FS']
    ci_Gf, ci_D = bt.ci(G_FM8), bt.ci(Dp); pv['H19c'] = max(bt.p_two(Dp), bt.p_le(G_FM8, 0.0)); degenerate = not (ci_Gf[1] > 0)
    got = dict(gain_FM8=ci_Gf, gain_one_heldout=bt.ci(G1), gain_three_heldout=bt.ci(G3), Dprime=ci_D, share_one_over_FM8=bt.ratio(G1, G_FM8), degenerate=degenerate, w1_one=bt.ci(X['SH1w1'] - X['FS']), w1_three=bt.ci(X['SH3w1'] - X['FS']))
    for k, v in J['H19c'].items():
        check(f'H19c.{k}', got[k], v)
    D3 = X['SH3'] - M['share'] * X['FM8'] - (1 - M['share']) * X['FS']; ci_D3 = bt.ci(D3); g3_half = bool(ci_D3[1] > 0); dG = X['SH3'] - X['SH1']; pv['H19h'] = bt.p_le(dG, M['avg']); ci_dG = bt.ci(dG)
    for k, v in dict(G3_minus_G1=ci_dG, D3_three_minus_half=ci_D3, g3_half=g3_half).items():
        check(f'H19h.{k}', v, J['H19h'][k])
    curve = {'centre only (FS)': 'FS', '1 held-out': 'SH1', '2 held-out': 'SH2', '3 held-out': 'SH3', '4 held-out': 'SH4', '6 held-out': 'SH6', '9 held-out': 'SH9', 'centre + 1 held-out': 'SHc1', 'centre + 3 held-out': 'SHc3',
             '1 held-out, x1': 'SH1w1', '3 held-out, x1': 'SH3w1', '4 held-out, x1': 'SH4w1', 'centre + 3 held-out, x1 (= FM8)': 'SHc3w1'}
    for k, v in J['k_curve'].items():
        x = X['SH4w1'] - X['SHc3w1'] if k not in curve else X[curve[k]] - X['FS']
        check(f'k_curve.{k}', bt.ci(x), v)

    # H19e, H19f
    pv['H19e'] = bt.p_le(X['FM'] - X['LS'], 0.0); ci_e = bt.ci(X['FM'] - X['LS'])
    d_f, d_f2, d_f3 = X['FM'] - X['FSpop4'], X['FM'] - X['FSx4'], X['FM'] - X['FSrst4']; T4 = M['rule_vs_pop4']; pv['H19f'] = max(bt.p_le(d_f, T4), bt.p_le(d_f2, T4), bt.p_le(d_f3, T4))
    f = dict(FM_minus_FSpop4=d_f, FM_minus_FSx4=d_f2, FM_minus_FSrst4=d_f3, FSpop4_minus_FS=X['FSpop4'] - X['FS'], FSrst4_minus_FS=X['FSrst4'] - X['FS'], FSx4_minus_FS=X['FSx4'] - X['FS'],
             FMpop4_minus_FSpop4=X['FMpop4'] - X['FSpop4'], FMx4_minus_FSx4=X['FMx4'] - X['FSx4'])
    for k, v in J['H19f'].items():
        check(f'H19f.{k}', bt.ci(f[k]), v)
    for nm, d_ in (('FSpop4', d_f), ('FSrst4', d_f3), ('FSx4', d_f2)):
        c95, c90 = bt.ci(d_), bt.ci(d_, lev=90)
        label = 'caught up within 4 pp' if c90[2] < T4 else ('leads by more than 4 pp' if c95[1] > T4 else 'not determined to lead by 4 pp')
        check(f'H19f_catchup.{nm}', dict(ci95=c95, ci90=c90, label=label), J['H19f_catchup'][nm])

    # p-values, Holm, verdicts
    adj = A.holm(pv)
    for k in J['p_raw']:
        check(f'p_raw.{k}', pv[k], J['p_raw'][k])
        check(f'p_holm.{k}', adj[k], J['p_holm'][k])
    verdict = lambda k, ok: 'SUPPORTED' if ok and adj[k] < 0.05 else 'not supported'
    V = dict(H19a=verdict('H19a', ci_c0[1] > M['curse_R0']), H19b=verdict('H19b', ci_c1[1] > M['curse_R1']),
             H19c='degenerate' if degenerate else ('one>=half' if ci_D[1] > 0 and adj['H19c'] < 0.05 else ('one<half' if ci_D[2] < 0 and adj['H19c'] < 0.05 else 'inconclusive')),
             H19h=verdict('H19h', ci_dG[1] > M['avg']), H19e=verdict('H19e', ci_e[1] > 0), H19f=verdict('H19f', min(bt.ci(d_f)[1], bt.ci(d_f2)[1], bt.ci(d_f3)[1]) > T4))
    for k, v in J['verdicts'].items():
        check(f'verdicts.{k}', V[k], v)

    # H19d (descriptive), dt asymmetry, planner-seed noise
    d = J['H19d_descriptive']
    fsc, fmc, fsw, fmw = X['FS.noflag'], X['FM8.noflag'], X['FS.noclip'], X['FM8.noclip']
    G_cl = fmc - fsc; Dret = G_cl - M['retain'] * G_FM8; ci_Graw, ci_Gcl, ci_Dret = bt.ci(G_FM8), bt.ci(G_cl), bt.ci(Dret)
    d_lab = 'retained' if (ci_Graw[1] > 0 and ci_Gcl[1] > 0 and ci_Dret[1] > 0) else ('contaminated' if (ci_Graw[1] > 0 and ci_Gcl[1] <= 0 <= ci_Gcl[2] and ci_Gcl[0] < M['retain'] * ci_Graw[0]) else 'inconclusive')
    for k, v in dict(label=d_lab, gain_raw=ci_Graw, gain_clean=ci_Gcl, D_retention=ci_Dret, gain_clean_clipflag=bt.ci(fmw - fsw)).items():
        check(f'H19d_descriptive.{k}', v, d[k])
    row, _ = A.explain(V['H19a'] == 'SUPPORTED', spec_ok, V['H19c'], V['H19h'] == 'SUPPORTED', d_lab, g3_half)
    check('explanation_row.row', row, J['explanation_row']['row'])
    dt = dict(FS_minus_FSold=X['FS'] - X['FSold'], FM_minus_FSold=X['FM'] - X['FSold'], FM_minus_FS=X['FM'] - X['FS'], LS_minus_FSold=X['LS'] - X['FSold'], LS_minus_FS=X['LS'] - X['FS'])
    for k, v in J['dt_asymmetry'].items():
        check(f'dt_asymmetry.{k}', bt.ci(dt[k]), v)
    for nm in ('FS', 'LS'):
        a0, a1 = X[nm], X[nm + 'ps2']; diff = a1 - a0
        got = dict(rate_orig=bt.ci(a0), rate_ps2=bt.ci(a1), diff=bt.ci(diff), flip_share=float(np.mean(a0 != a1)), sd_diff=float(diff.std(ddof=1)),
                   sd_of_one_run=float(diff.std(ddof=1) / np.sqrt(2)), halfwidth_planner_only_pp=float(196 * diff.std(ddof=1) / np.sqrt(2) / np.sqrt(n)))
        for k, v in J['planner_seed'][nm].items():
            check(f'planner_seed.{nm}.{k}', got[k], v)

    print('== paper/support/stats/spike19_matched/matched_confirmation.json (post hoc: candidates and plannings matched)')
    W = json.load(open(MATCHED))
    cell = dict(FS8=X['FS'], FM8=X['FM8'], LS8=X['LS'], LM8_max=X['LM8'], LM8_hit06=X['LM8h'], FS11=X['FM.center11'], FM11=X['FM'], LS11=X['LM.center11'],
                LM11_max=X['LM'], LM11_hit06=X['LMh'], FSx4=X['FSx4'], FMx4=X['FMx4'])
    ci = lambda x: [round(float(v), 6) for v in bt.ci(np.asarray(x, float))]
    for k, v in W['cells'].items():
        check(f'matched cells.{k}', round(100 * float(cell[k].mean()), 3), v)

    def two_by_two(FS, FM, LS, LM):
        o = dict(level={k: round(100 * float(np.mean(v)), 3) for k, v in dict(FS=FS, FM=FM, LS=LS, LM=LM).items()})
        o['scoring_on_fitted(FM-FS)'] = ci(FM - FS); o['scoring_on_learned(LM-LS)'] = ci(LM - LS)
        o['estimator_single(LS-FS)'] = ci(LS - FS); o['estimator_multi(LM-FM)'] = ci(LM - FM)
        o['scoring_main'] = ci(((FM - FS) + (LM - LS)) / 2); o['estimator_main'] = ci(((LS - FS) + (LM - FM)) / 2)
        o['main_diff(scoring-estimator)'] = ci(((FM - FS) + (LM - LS)) / 2 - ((LS - FS) + (LM - FM)) / 2)
        o['interaction((LM-LS)-(FM-FS))'] = ci((LM - LS) - (FM - FS))
        return o
    tables = {'2x2_paper_mixed(FS8,FM11,LS8,LM11max)': ('FS8', 'FM11', 'LS8', 'LM11_max'), '2x2_c8_LM=max': ('FS8', 'FM8', 'LS8', 'LM8_max'), '2x2_c8_LM=hit06': ('FS8', 'FM8', 'LS8', 'LM8_hit06'),
              '2x2_c11_LM=max': ('FS11', 'FM11', 'LS11', 'LM11_max'), '2x2_c11_LM=hit06': ('FS11', 'FM11', 'LS11', 'LM11_hit06'),
              '2x2_c11_fitted_control_FSx4(FSx4,FM11,LS11,LM11max)': ('FSx4', 'FM11', 'LS11', 'LM11_max'), '2x2_c11_fitted_clean_pair(FSx4,FMx4,LS11,LM11max)': ('FSx4', 'FMx4', 'LS11', 'LM11_max')}
    for t, names in tables.items():
        got = two_by_two(*(cell[k] for k in names))
        for k, v in W[t].items():
            check(f'matched {t.split("(")[0]} {k}', got[k], v, 1e-6)
    pairs = {'planning_only': [('FS11', 'FS8'), ('LS11', 'LS8'), ('FSx4', 'FS8'), ('FS11', 'FSx4')],
             'vs_FSx4': [('FM11', 'FSx4'), ('FMx4', 'FSx4'), ('FM11', 'FMx4'), ('LS8', 'FSx4'), ('LS11', 'FSx4'), ('LM11_max', 'FSx4'), ('LM11_hit06', 'FSx4'), ('LM8_max', 'FSx4')],
             'same_pool_FM_minus_LS': [('FM8', 'LS8'), ('FM11', 'LS11'), ('FM11', 'LS8')]}
    for t, ps in pairs.items():
        assert len(ps) == len(W[t]), t
        for (a, b), (k, v) in zip(ps, W[t].items()):
            check(f'matched {t} {a}-{b}', ci(cell[a] - cell[b]), v, 1e-6)

    print(f"\n{COUNT['ok']} OK, {COUNT['bad']} MISMATCH")
    return 1 if COUNT['bad'] else 0


if __name__ == '__main__':
    sys.exit(main())
