"""spike17a offline analysis (pure numpy on the per-episode pickles .scratch/s17a/ep/<tag>_<seed>.pkl). Rules: hypothesis card section v10.
usage: analyze17a.py <tag> <set: new|smoke> [--n N] [--block 50] [--final] [--out DIR]
Seeds: the first N seeds of the set (N = --n, default the largest multiple of --block that is fully decided; "decided" = a pickle or an .err.json exists). Seeds with an .err.json are EXCLUDED FROM EVERY CONDITION and listed;
  more than 5 % excluded -> everything is reported as descriptive and the run is flagged STOP. N_used < 400 -> everything descriptive (card, stopping rule 1/4).
Output directory: official = results/spike17a (summary.json, table.md). It is written only for set=new AND (N_planned >= 500 or --final); an existing summary.json is NEVER overwritten (exit). Anything else (n < 500 without --final, set=smoke) goes to
  .scratch/s17a/prelim_out (new) or .scratch/s17a/smoke_out (smoke), or to --out (an --out inside results/spike17a follows the official rules).
Selection rules: centre-only conditions (A, R1, L0) pick argmin of the centre score; every condition with members uses the PRIMARY aggregator (results/spike17a/calib.json, picked on CAL) over centre + 3 members.
Estimators: the c8 outcome of the K=2 conditions (Bw0.1 .. Bw2, C1, D1) is the MEAN over its two independent member draws; the first draw alone is a sensitivity. The secondary 's3' estimator averages the original and the 2 re-executed noise streams (R0- and R1-centred c8 only).
Bootstrap: 20000 paired resamples over episodes, one shared resample index for every contrast (rng 17)."""
import sys, os, json, pickle, argparse, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..')); EPD = os.path.join(ROOT, '.scratch/s17a/ep'); RES = os.path.join(ROOT, 'results/spike17a')
OFFICIAL = os.environ.get('S17_OFFICIAL_DIR', RES)      # test hook only: lets the S8 protections be exercised on a scratch directory; calib.json is always read from RES
SEEDS = dict(new=list(range(707000, 707500)), smoke=list(range(1000, 1050)) + list(range(2000, 2150)))
WIDTHS = (0.1, 0.25, 0.5, 1.0, 2.0); WN = [f'Bw{w:g}' for w in WIDTHS]; WLOW = ('Bw0.01', 'Bw0.001'); AGGS = ['mean', 'cmean', 'hit04', 'hit06', 'max']
K2 = ('Bw0.1', 'Bw0.25', 'Bw0.5', 'Bw1', 'Bw2', 'C1', 'D1')          # conditions with two independent member draws
BAR_A, MARG_B, BAR_C, BAR_E, BAR_G = 5.0, 5.0, 4.0, 4.0, 4.0                       # pp; see the v10 card
EQ_A, EQ_PSI, EQ_E = 5.0, 3.0, 5.0                                     # equivalence half-widths (pp): Delta (90% CI), Psi (90% CI), H17e (90% CI)
LEAD_TESTD, TUNE_BAR = 5.6, 3.0                                        # H17f: B - C-ens on TEST-D (v9); pp of width tuning that would discount the lead
NAN3 = (float('nan'),) * 3
# ------------------------------------------------------------------------------------------------ selection
def pick(rec, name, pool, agg):
    """global candidate id selected for condition `name` from pool c8 / c11 with aggregator agg (centre-only conditions ignore agg); None if the pool is not available."""
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0); ids = np.asarray(c['pool']); n8 = len(rec['C8'][c['center']])
    if pool == 'c8': S, ids = S[:n8], ids[:n8]
    elif c['n_extra'] == 0: return None
    if S.shape[1] == 1: j = int(np.argmin(S[:, 0]))
    else:
        if agg == 'mean': key = S.mean(1)
        elif agg == 'cmean': key = np.minimum(S, 0.2).mean(1)
        elif agg == 'max': key = S.max(1) + 1e-3 * S.mean(1)
        else: key = -(S < float(agg[3:]) / 100).mean(1) + 1e-3 * S.mean(1)
        j = int(np.argmin(key))
    return int(ids[j])
def val(rec, i, mode):
    """outcome of candidate i: succ (original stream) | s3 (mean over original + 2 re-executed noise streams; nan if not re-executed) | dist (min(min tip distance, 0.5) in m)"""
    if i is None: return np.nan
    if mode == 'succ': return float(rec['succ'][i])
    if mode == 'dist': return float(min(rec['dist'][i], 0.5))
    if mode == 's3':
        if 'succ_rep' not in rec: return np.nan
        v = np.concatenate([[rec['succ'][i]], rec['succ_rep'][:, i]]); return float(v.mean()) if not np.isnan(v).any() else np.nan
def select(rec, name, pool, agg, mode='succ'): return val(rec, pick(rec, name, pool, agg), mode)       # also used by check_refs17.py
def _cen_only(rec, name):
    """the c11 pool of condition `name` scored by the centre column only (control: extra candidates without multi-model scoring)"""
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0)[:, 0]; ids = np.asarray(c['pool'])
    return float('nan') if c['n_extra'] == 0 else float(rec['succ'][ids[int(np.argmin(S))]])
# ------------------------------------------------------------------------------------------------ bootstrap
class Boot:
    def __init__(self, n, B=20000): self.n = n; self.idx = np.random.default_rng(17).integers(0, n, (B, n)); self.B = B
    def m(self, x): return np.asarray(x, float)[self.idx].mean(1)
    def ci(self, x, lev=95):
        x = np.asarray(x, float)
        if np.isnan(x).any(): return NAN3
        b = self.m(x) * 100; a = (100 - lev) / 2; return float(100 * x.mean()), float(np.percentile(b, a)), float(np.percentile(b, 100 - a))
    def p_le(self, x, thr):
        x = np.asarray(x, float); return 1.0 if np.isnan(x).any() else max(float((self.m(x) * 100 <= thr).mean()), 1 / (self.B + 1))        # one-sided p for H0: effect <= thr
    def p_two(self, x):
        x = np.asarray(x, float)
        if np.isnan(x).any(): return 1.0
        b = self.m(x) * 100; return min(1.0, 2 * max(min(float((b <= 0).mean()), float((b >= 0).mean())), 1 / (self.B + 1)))
    def ratio(self, xt, xb, lev=95):
        """failure reduction (mean xt - mean xb) / (1 - mean xb), in %, with paired bootstrap CI"""
        xt, xb = np.asarray(xt, float), np.asarray(xb, float)
        if np.isnan(xt).any() or np.isnan(xb).any(): return NAN3
        f = lambda t, b: (t - b) / np.maximum(1 - b, 1e-2) * 100; a = (100 - lev) / 2; r = f(self.m(xt), self.m(xb)); return float(f(xt.mean(), xb.mean())), float(np.percentile(r, a)), float(np.percentile(r, 100 - a))
def fmt(t): return 'n/a' if np.isnan(t[0]) else f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def within(ci90, h): return (not np.isnan(ci90[0])) and ci90[1] > -h and ci90[2] < h
def holm(p):
    order = sorted(p, key=p.get); adj = {}; run = 0.0
    for i, k in enumerate(order): run = max(run, min(1.0, (len(p) - i) * p[k])); adj[k] = run
    return adj
# ------------------------------------------------------------------------------------------------ interpretation table fixed in advance; first matching row wins
def summary_row(a, b, c, ucheck):
    """a: H17a label, b: H17b label, c: H17c label, ucheck: (Bw1-Bw0.1)-(C2-C1) CI lower > 0 (width effect larger than the size effect alone)"""
    if a == 'decreasing': return 'R7', 'the Laplace w=1 spread is too wide (classical side not tuned); see H17c for the mechanism'
    if a == 'increasing' and b == 'Laplace better' and c == 'below bar':
        return ('R1', 'the gain rises with the width of the parameter uncertainty') if ucheck else ('R1x', 'the gain rises with perturbation size; (Bw1-Bw0.1) is not clearly larger than (C2-C1), so it is not attributed to representing uncertainty')
    if a == 'increasing' and b == 'Laplace better' and c == 'supported': return 'R2', 'both hold; the D1 and Bw1 gains are reported, with no single mechanism claimed'
    if a == 'increasing' and b == 'non-inferior': return 'R3', 'the gain rises with perturbation size but does not need the posterior shape; no uncertainty claim'
    if a == 'flat' and b == 'non-inferior' and c == 'supported': return 'R4', 'not related to parameter uncertainty; mechanism undetermined'
    if a == 'flat' and b == 'non-inferior' and c == 'below bar': return 'R5', 'small perturbations help only when the centre is wrong; not a general sensitivity'
    if a == 'flat' and b == 'Laplace better': return 'R6', 'compare C1 - Bw0.1 (same size, shape only): if C1 is worse the shape carries information; otherwise treated as noise, no mechanism claimed'
    if a == 'best width': return 'R8', 'the gain is largest at an intermediate width (not flat); no acting-on-uncertainty claim unless H17b = Laplace better and H17c = below bar; see the 2x2 and H17c for the mechanism'
    return 'R9', 'report numbers and intervals; no mechanism is claimed'
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('set'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--block', type=int, default=50); ap.add_argument('--start', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--final', action='store_true')
    a = ap.parse_args(); allseeds = SEEDS[a.set][a.start:]; have = 0
    pk = lambda s: os.path.join(EPD, f'{a.tag}_{s}.pkl'); er = lambda s: os.path.join(EPD, f'{a.tag}_{s}.err.json')
    while have < len(allseeds) and (os.path.exists(pk(allseeds[have])) or os.path.exists(er(allseeds[have]))): have += 1
    n_plan = a.n or (have // a.block) * a.block or have; assert 0 < n_plan <= have, f'only {have} decided episodes'
    used = [s for s in allseeds[:n_plan] if os.path.exists(pk(s))]; excl = [s for s in allseeds[:n_plan] if not os.path.exists(pk(s))]; n = len(used); recs = [pickle.load(open(pk(s), 'rb')) for s in used]
    # ---- output directory and overwrite protection
    official_default = a.set == 'new' and (n_plan >= 500 or a.final)
    out = a.out or (OFFICIAL if official_default else os.path.join(ROOT, '.scratch/s17a', 'prelim_out' if a.set == 'new' else 'smoke_out')); official = os.path.abspath(out) == os.path.abspath(OFFICIAL) or os.path.abspath(out).startswith(os.path.abspath(OFFICIAL) + os.sep)
    if official:
        if not official_default: sys.exit(f'refuse: results/spike17a is written only for set=new with N_planned >= 500 or --final (set={a.set}, N_planned={n_plan}); drop --out to use the preliminary directory')
        if os.path.exists(os.path.join(out, 'summary.json')): sys.exit(f'refuse: {out}/summary.json exists and is never overwritten (move it away deliberately if a rerun is really intended)')
    os.makedirs(out, exist_ok=True)
    excl_frac = len(excl) / n_plan; stop_flag = excl_frac > 0.05; confirm = (n >= 400) and not stop_flag
    cal = json.load(open(os.path.join(RES, 'calib.json'))); PRIM = cal['primary_aggregator']; bt = Boot(n); cache = {}
    def sel(name, pool='c8', agg=None, mode='succ', k2=True):
        """per-episode outcome array. c8 of the K=2 conditions = mean over the two member draws unless k2=False (first draw only)."""
        agg = agg or PRIM; key = (name, pool, agg, mode, k2)
        if key not in cache:
            o = []
            for r in recs:
                nm = [name] + ([name + '.k2'] if pool == 'c8' and k2 and name in K2 and name + '.k2' in r['conds'] else [])
                o.append(np.mean([val(r, pick(r, x, pool, agg), mode) for x in nm]))
            cache[key] = np.array(o)
        return cache[key]
    conds = list(recs[0]['conds'].keys()); J = dict(n_used=n, n_planned=n_plan, tag=a.tag, set=a.set, primary_aggregator=PRIM, seeds=[used[0], used[-1]], excluded_seeds=excl, excluded_fraction=excl_frac, confirmatory=bool(confirm), official_output=bool(official)); L = []
    A, R1, L0 = sel('A'), sel('R1'), sel('L0'); BASE = dict(R0=A, R1=R1, L=L0); base_of = lambda c: BASE[recs[0]['conds'][c]['center']]
    DESC = '' if confirm else '[DESCRIPTIVE ONLY] '
    L.append(f'# spike17a results (tag {a.tag}, set {a.set}, N_planned {n_plan}, N_used {n}, primary aggregator {PRIM}, bootstrap 20000 paired)\n')
    L.append(f'Excluded seeds (excluded from EVERY condition): {len(excl)} ({100*excl_frac:.1f} %) {excl}' + ('  **STOP: more than 5 % excluded; all verdicts below are descriptive**' if stop_flag else ''))
    L.append(f'Confirmatory verdicts allowed (N_used >= 400 and exclusion <= 5 %): **{confirm}**' + ('' if confirm else '  -> every verdict below is DESCRIPTIVE (card stopping rules).') + '\n')
    # ================================================================ 1. levels
    L.append('## 1. Success of the selected candidate (%, 95% CI), by condition and pool (K=2 conditions: mean of the two member draws)\n\n| condition | centre | members | c8 (scoring only) | c11 (+ 3 member-own-best / restart candidates) |\n|---|---|---|---|---|'); J['levels'] = {}
    for c in conds:
        r0 = recs[0]['conds'][c]; row = []
        for p in ('c8', 'c11'):
            x = sel(c, p); row.append('-' if np.isnan(x).all() else (lambda t: f'{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]')(bt.ci(x)) if not np.isnan(x).any() else 'partial'); J['levels'].setdefault(c, {})[p] = None if np.isnan(x).any() else bt.ci(x)
        L.append(f"| {c} | {r0['center']} | {r0['mem_kind'] or '-'}{'/' + r0['split'] if r0.get('split') else ''} | {row[0]} | {row[1]} |")
    # ================================================================ 2. gains
    gl = [c for c in conds if c not in ('A', 'R1', 'L0') and not c.endswith('.k2')]
    L.append('\n## 2. Paired gain over the centre-only base of the same centre (pp [95% CI]): A for R0-centred, R1 for R1-centred, L0 for learned-centred\n\n| condition | c8 gain | c11 gain |\n|---|---|---|'); J['gains'] = {}
    for c in gl:
        g8 = sel(c) - base_of(c); g11 = sel(c, 'c11') - base_of(c); J['gains'][c] = dict(c8=bt.ci(g8), c11=bt.ci(g11)); L.append(f"| {c} | {fmt(J['gains'][c]['c8'])} | {fmt(J['gains'][c]['c11'])} |")
    # ================================================================ 3. confirmatory family
    pv = {}; L.append(f'\n## 3. Pre-registered hypotheses (v10 card) {DESC}\n')
    lw = np.log2(np.array(WIDTHS)); cc = lw - lw.mean(); coef = cc / (cc ** 2).sum() * (lw[-1] - lw[0])
    def delta_psi(Gd):
        Dr = sum(co * Gd[w] for co, w in zip(coef, WIDTHS)); Ps = (Gd[0.25] + Gd[0.5] + Gd[1.0]) / 3 - (Gd[0.1] + Gd[2.0]) / 2; return Dr, Ps
    G = {w: sel(f'Bw{w:g}') - A for w in WIDTHS}; Dr, Ps = delta_psi(G); Gbar = sum(G.values()) / 5
    ci_D, ci_D90, ci_P, ci_P90, ci_Gb = bt.ci(Dr), bt.ci(Dr, 90), bt.ci(Ps), bt.ci(Ps, 90), bt.ci(Gbar); gci = {w: bt.ci(G[w]) for w in WIDTHS}
    steps = [float((G[WIDTHS[i + 1]] - G[WIDTHS[i]]).mean() * 100) for i in range(4)]; mono = all(np.sign(x) == np.sign(ci_D[0]) for x in steps) if ci_D[0] != 0 else False
    pv['H17a'] = bt.p_two(Dr)
    degen_a = all(g[1] <= 0 <= g[2] for g in gci.values()); varies = abs(ci_D[0]) >= BAR_A and (ci_D[1] > 0 or ci_D[2] < 0)
    flat = within(ci_D90, EQ_A) and within(ci_P90, EQ_PSI) and ci_Gb[1] > 0; peak = ci_P[1] > 0
    # 2x2 (shape vs size) -- c8, K=2 where available
    Bw01, Bw1c, C1c, C2c = sel('Bw0.1'), sel('Bw1'), sel('C1'), sel('C2')
    two = dict(shape_small_C1_minus_Bw0_1=bt.ci(C1c - Bw01), shape_large_C2_minus_Bw1=bt.ci(C2c - Bw1c), size_Laplace_Bw1_minus_Bw0_1=bt.ci(Bw1c - Bw01), size_iso_C2_minus_C1=bt.ci(C2c - C1c), width_minus_size=bt.ci((Bw1c - Bw01) - (C2c - C1c)))
    ucheck = bool(two['width_minus_size'][1] > 0); J['two_by_two'] = two
    J['H17a'] = dict(gain_by_width={f'{w:g}': gci[w] for w in WIDTHS}, delta=ci_D, delta_90=ci_D90, psi=ci_P, psi_90=ci_P90, mean_gain=ci_Gb, adjacent_steps_pp=steps, monotone_point_estimates=bool(mono), varies=bool(varies), degenerate=bool(degen_a), flat=bool(flat), peak=bool(peak))
    # H17b (IUT p: non-inferiority AND C1 gain > 0)
    db = C1c - Bw1c; cib, cib90 = bt.ci(db), bt.ci(db, 90); gC1, gBw1 = C1c - A, Bw1c - A; cg1, cgb = bt.ci(gC1), bt.ci(gBw1)
    p_ni, p_gain = bt.p_le(db, -MARG_B), bt.p_le(gC1, 0.0); pv['H17b'] = max(p_ni, p_gain)
    nib = cib90[1] > -MARG_B; c1ok = cg1[0] >= BAR_G and cg1[1] > 0; lapb = cib[2] < 0 and cib[0] <= -MARG_B; degen_b = (cg1[1] <= 0 <= cg1[2]) and (cgb[1] <= 0 <= cgb[2])
    J['H17b'] = dict(C1_minus_Bw1=cib, C1_minus_Bw1_90=cib90, C2_minus_Bw1=bt.ci(C2c - Bw1c), C1_gain=cg1, Bw1_gain=cgb, p_noninferiority=p_ni, p_C1_gain=p_gain, noninferior=bool(nib), C1_gain_ok=bool(c1ok), laplace_better=bool(lapb), degenerate=bool(degen_b))
    # H17c (pp + failure-reduction ratios)
    D1c = sel('D1'); gD = D1c - R1; cig, cig90 = bt.ci(gD), bt.ci(gD, 90); pv['H17c'] = bt.p_le(gD, 0.0); vc = cig[0] >= BAR_C and cig[1] > 0; low = cig90[2] < BAR_C
    rD, rC = bt.ratio(D1c, R1), bt.ratio(C1c, A); low_ratio = low and rD[2] < rC[0]
    J['H17c'] = dict(D1_minus_R1=cig, D1_minus_R1_90=cig90, D2_minus_R1=bt.ci(sel('D2') - R1), fail_reduction_D1=rD, fail_reduction_C1=rC, below_bar_pp=bool(low), below_bar_confirmed_by_ratio=bool(low_ratio), supported=bool(vc))
    # H17e: same models, same rule, only the candidate source differs
    B11, Fm, Fc = sel('Bw1', 'c11', k2=False), sel('Fm', 'c11'), sel('F', 'c11')
    Q = B11 - Fm; ciq, ciq90 = bt.ci(Q), bt.ci(Q, 90); pv['H17e'] = bt.p_le(Q, 0.0); ve = ciq[0] >= BAR_E and ciq[1] > 0; eq = within(ciq90, EQ_E); worse = ciq[0] <= -BAR_E and ciq[2] < 0
    cen_only = np.array([_cen_only(r, 'Bw1') for r in recs])
    J['H17e'] = dict(Bw1c11_minus_Fm=ciq, Bw1c11_minus_Fm_90=ciq90, Bw1c11_minus_F=bt.ci(B11 - Fc), Bw1c11_centre_only_minus_F=bt.ci(cen_only - Fc), Fm_minus_F=bt.ci(Fm - Fc), F_gain=bt.ci(Fc - A), Fm_gain=bt.ci(Fm - A), Bw1c11_gain=bt.ci(B11 - A), supported=bool(ve), equivalent=bool(eq), restart_better=bool(worse))
    adj = holm(pv); J['holm'] = dict(raw=pv, adjusted=adj); ok = lambda k: adj[k] < 0.05
    # labels
    if degen_a: la = 'degenerate'
    elif varies and ci_D[0] > 0 and ok('H17a'): la = 'increasing'
    elif varies and ci_D[0] < 0 and ok('H17a'): la = 'decreasing'
    elif peak: la = 'best width'
    elif flat: la = 'flat'
    else: la = 'unclear'
    if lapb: lb = 'Laplace better'
    elif nib and c1ok and ok('H17b'): lb = 'non-inferior'
    elif degen_b: lb = 'degenerate'
    else: lb = 'unclear'
    if vc and ok('H17c'): lc = 'supported'
    elif low_ratio: lc = 'below bar'
    elif low: lc = 'base-rate limited (indistinguishable)'
    else: lc = 'unclear'
    le = 'supported' if ve and ok('H17e') else 'restart better' if worse else 'equivalent' if eq else 'unclear'
    row_id, row_txt = summary_row(la, lb, lc, ucheck); J['labels'] = dict(H17a=la, H17b=lb, H17c=lc, H17e=le); J['summary_row'] = dict(id=row_id, text=row_txt, confirmatory=bool(confirm))
    L.append(f"**H17a** (c8 scoring gain vs Laplace width, R0 centre, K=2 mean): gain by width " + ', '.join(f"x{w:g}: {fmt(gci[w])}" for w in WIDTHS) + f".\nDelta (fitted change x0.1 -> x2) = {fmt(ci_D)} (90% CI [{ci_D90[1]:+.1f}, {ci_D90[2]:+.1f}]); Psi = mean(G.25,G.5,G1) - mean(G.1,G2) = {fmt(ci_P)} (90% [{ci_P90[1]:+.1f}, {ci_P90[2]:+.1f}]); mean gain {fmt(ci_Gb)}; adjacent steps {', '.join(f'{x:+.1f}' for x in steps)}; monotone = {mono}; raw p (two-sided, on Delta) {pv['H17a']:.4f}.\n"
             f"varies (|Delta| >= {BAR_A}, CI excludes 0) = {varies}; degenerate (every width gain CI contains 0) = {degen_a}; peak (Psi CI lower > 0) = {peak}; FLAT (Delta 90% in +-{EQ_A} AND Psi 90% in +-{EQ_PSI} AND mean-gain CI lower > 0) = {flat}.  **Label: {la}**\n")
    L.append(f"**H17b** (isotropic small members vs Laplace w=1, c8, K=2 mean): C1 - Bw1 = {fmt(cib)} (90% [{cib90[1]:+.1f}, {cib90[2]:+.1f}]); C2 - Bw1 = {fmt(J['H17b']['C2_minus_Bw1'])} (C2's chain-state scatter is about 1.4x Bw1's, so 'same size' holds in prior units only); C1 gain {fmt(cg1)}, Bw1 gain {fmt(cgb)}. Non-inferior (90% lower > -{MARG_B}) = {nib}; C1 gain >= {BAR_G:g} pp with CI lower > 0 = {c1ok}; Laplace better (<= -{MARG_B}, CI upper < 0) = {lapb}; IUT raw p = max({p_ni:.4f}, {p_gain:.4f}) = {pv['H17b']:.4f}.  **Label: {lb}**\n")
    L.append(f"**H17c** (R1 + isotropic members vs R1, c8, K=2 mean; PARAMETER uncertainty only, execution noise and model-class error are not excluded): D1 - R1 = {fmt(cig)} (90% [{cig90[1]:+.1f}, {cig90[2]:+.1f}]); D2 - R1 = {fmt(J['H17c']['D2_minus_R1'])}. Failure reduction (% of the remaining failures): D1 {fmt(rD)}, C1 {fmt(rC)}. Supported (>= {BAR_C:g} and CI lower > 0) = {vc}; below bar in pp (90% upper < {BAR_C:g}) = {low}; below bar AND ratio CI upper ({rD[2]:+.1f}) < C1 ratio ({rC[0]:+.1f}) = {low_ratio}; raw one-sided p {pv['H17c']:.4f}.  **Label: {lc}**\n")
    L.append(f"**H17e** (same models and rule, only the candidate source differs): Bw1(c11) - Fm = {fmt(ciq)} (90% [{ciq90[1]:+.1f}, {ciq90[2]:+.1f}]). Descriptive: Bw1(c11) - F {fmt(J['H17e']['Bw1c11_minus_F'])}; Bw1(c11, centre-only scoring) - F {fmt(J['H17e']['Bw1c11_centre_only_minus_F'])}; Fm - F {fmt(J['H17e']['Fm_minus_F'])}; gains over A: F {fmt(J['H17e']['F_gain'])}, Fm {fmt(J['H17e']['Fm_gain'])}, Bw1(c11) {fmt(J['H17e']['Bw1c11_gain'])}. Supported (>= {BAR_E:g}, CI lower > 0) = {ve}; equivalent (90% inside +-{EQ_E:g}) = {eq}; restart better (<= -{BAR_E:g}, CI upper < 0) = {worse}; raw one-sided p {pv['H17e']:.4f}.  **Label: {le}**\n")
    L.append('Holm (family H17a, H17b, H17c, H17e; alpha 0.05 family-wise): ' + ', '.join(f'{k} raw {pv[k]:.4f} adj {adj[k]:.4f}' for k in pv) + '\n')
    L.append(f"**Summary of labels** {DESC}: H17a = {la}, H17b = {lb}, H17c = {lc}  ->  {row_txt}\n")
    L.append(f"**2x2 shape vs size (c8)**: shape at small size C1 - Bw0.1 {fmt(two['shape_small_C1_minus_Bw0_1'])}; shape at large size C2 - Bw1 {fmt(two['shape_large_C2_minus_Bw1'])}; size with Laplace shape Bw1 - Bw0.1 {fmt(two['size_Laplace_Bw1_minus_Bw0_1'])}; size with isotropic shape C2 - C1 {fmt(two['size_iso_C2_minus_C1'])}; (Bw1 - Bw0.1) - (C2 - C1) = {fmt(two['width_minus_size'])} (CI lower > 0 = {ucheck}).\n")
    # ---- sensitivities of the primary estimates (descriptive)
    sens = {}
    F1 = {w: sel(f'Bw{w:g}', k2=False) - A for w in WIDTHS}; D_1, P_1 = delta_psi(F1); sens['first_draw_only'] = dict(delta=bt.ci(D_1), psi=bt.ci(P_1), C1_minus_Bw1=bt.ci(sel('C1', k2=False) - sel('Bw1', k2=False)), D1_minus_R1=bt.ci(sel('D1', k2=False) - R1))
    G3 = {w: sel(f'Bw{w:g}', mode='s3') - sel('A', mode='s3') for w in WIDTHS}; D_3, P_3 = delta_psi(G3); A3, R13 = sel('A', mode='s3'), sel('R1', mode='s3')
    sens['three_streams'] = dict(delta=bt.ci(D_3), psi=bt.ci(P_3), C1_minus_Bw1=bt.ci(sel('C1', mode='s3') - sel('Bw1', mode='s3')), D1_minus_R1=bt.ci(sel('D1', mode='s3') - R13), C1_gain=bt.ci(sel('C1', mode='s3') - A3), Bw1_gain=bt.ci(sel('Bw1', mode='s3') - A3), D1_gain=bt.ci(sel('D1', mode='s3') - R13), A_level=bt.ci(A3), R1_level=bt.ci(R13))
    if 'succ_rep' in recs[0]:
        ids = lambda r: sorted(set(r['C8']['R0']) | set(r['C8']['R1'])); fl = np.concatenate([(r['succ_rep'][:, ids(r)] != r['succ'][ids(r)][None]).ravel() for r in recs]); sens['stream_flip_fraction_c8_R0_R1'] = float(fl.mean())
    J['sensitivity'] = sens
    L.append('**Sensitivities (descriptive)**\n'); L.append(f"- first member draw only (K=1): Delta {fmt(sens['first_draw_only']['delta'])}, Psi {fmt(sens['first_draw_only']['psi'])}, C1 - Bw1 {fmt(sens['first_draw_only']['C1_minus_Bw1'])}, D1 - R1 {fmt(sens['first_draw_only']['D1_minus_R1'])}")
    s3 = sens['three_streams']; L.append(f"- secondary estimator, mean of 3 execution-noise streams (R0/R1-centred c8 only): Delta {fmt(s3['delta'])}, Psi {fmt(s3['psi'])}, C1 - Bw1 {fmt(s3['C1_minus_Bw1'])}, D1 - R1 {fmt(s3['D1_minus_R1'])}; gains C1 {fmt(s3['C1_gain'])}, Bw1 {fmt(s3['Bw1_gain'])}, D1 {fmt(s3['D1_gain'])}; A level {s3['A_level'][0]:.1f}, R1 level {s3['R1_level'][0]:.1f}" + (f"; fraction of executions that flip with a new noise stream: {100*sens['stream_flip_fraction_c8_R0_R1']:.1f} %" if 'stream_flip_fraction_c8_R0_R1' in sens else '') + '\n')
    # ---- Delta and Psi for every aggregator
    L.append('**Delta and Psi by aggregator (descriptive, 95% CI)**\n\n| aggregator | Delta | Psi | mean gain |\n|---|---|---|---|'); J['agg_delta_psi'] = {}
    for ag in AGGS:
        Ga = {w: sel(f'Bw{w:g}', agg=ag) - A for w in WIDTHS}; Da, Pa = delta_psi(Ga); ga = sum(Ga.values()) / 5; J['agg_delta_psi'][ag] = dict(delta=bt.ci(Da), psi=bt.ci(Pa), mean_gain=bt.ci(ga)); L.append(f"| {ag} | {fmt(bt.ci(Da))} | {fmt(bt.ci(Pa))} | {fmt(bt.ci(ga))} |")
    # ================================================================ 4. descriptive
    L.append('\n## 4. Descriptive (not in Holm)\n')
    Lb8, Bw1_8 = sel('Lb'), sel('Bw1')
    cell = dict(R0_lap=Bw1_8, R0_net=sel('E2'), L_lap=sel('E1'), L_net=Lb8)
    ce = 0.5 * ((cell['L_net'] - cell['R0_net']) + (cell['L_lap'] - cell['R0_lap'])); me = 0.5 * ((cell['L_net'] - cell['L_lap']) + (cell['R0_net'] - cell['R0_lap'])); it = (cell['L_net'] - cell['R0_net']) - (cell['L_lap'] - cell['R0_lap']); tot = cell['L_net'] - cell['R0_lap']
    J['H17d'] = dict(cells={k: bt.ci(v) for k, v in cell.items()}, total_gap_Lb_minus_Bw1=bt.ci(tot), centre_effect=bt.ci(ce), member_effect=bt.ci(me), interaction=bt.ci(it))
    L.append(f"**H17d** (2x2 on c8 levels; learned vs Laplace): cells R0xLap {J['H17d']['cells']['R0_lap'][0]:.1f}, R0xnets {J['H17d']['cells']['R0_net'][0]:.1f}, LxLap {J['H17d']['cells']['L_lap'][0]:.1f}, Lxnets (=B members, hit06) {J['H17d']['cells']['L_net'][0]:.1f}. Total gap {fmt(J['H17d']['total_gap_Lb_minus_Bw1'])}; centre effect {fmt(J['H17d']['centre_effect'])}; member effect {fmt(J['H17d']['member_effect'])}; interaction {fmt(J['H17d']['interaction'])}.\n")
    # ---- H17f with the same-centre identity and the v9 pairing
    lead = {f'{w:g}': bt.ci(Lb8 - sel(f'Bw{w:g}')) for w in WIDTHS}; rescue = {f'{w:g}': bt.ci(G[w] - G[1.0]) for w in WIDTHS if w != 1.0}
    Lb11, Bw11 = sel('Lb', 'c11'), sel('Bw1', 'c11', k2=False); Lb11max = sel('Lb', 'c11', agg='max')
    f_all_below = all(v[2] < LEAD_TESTD for v in rescue.values()); f_tunable = any(v[1] >= TUNE_BAR for v in rescue.values()); f_x = max(max(abs(v[1]), abs(v[2])) for v in rescue.values())
    J['H17f'] = dict(lead_over_width_c8=lead, width_rescue_Bw_w_minus_Bw1=rescue, lead_c11_hit06=bt.ci(Lb11 - Bw11), v9_pairing_Lb_c11_max_minus_Bw1_c11_hit06=bt.ci(Lb11max - Bw11), all_rescue_upper_below_5_6=bool(f_all_below), some_rescue_lower_ge_3=bool(f_tunable), rescue_abs_bound=float(f_x))
    reading = ('width alone does not recover the whole TEST-D lead (every Bw_w - Bw1 CI upper bound < 5.6)' if f_all_below else '') + ('; ' if f_all_below and f_tunable else '') + ('the classical width has clear room for tuning, which reduces the lead (some Bw_w - Bw1 CI lower bound >= +3)' if f_tunable else '') or f'the effect of width is within +-{f_x:.1f} pp'
    L.append(f"**H17f** (learned lead; Lb = the B members but scored with hit06): Lb - Bw_w (c8) " + ', '.join(f'x{w}: {fmt(v)}' for w, v in lead.items()) + f"; c11 same rule Lb - Bw1 {fmt(J['H17f']['lead_c11_hit06'])}; v9 pairing (Lb c11/max - Bw1 c11/hit06) {fmt(J['H17f']['v9_pairing_Lb_c11_max_minus_Bw1_c11_hit06'])}.\n"
             f"Width rescue (same centre, same candidates; lead(w) = lead(1) - rescue(w)): Bw_w - Bw1 " + ', '.join(f'x{w}: {fmt(v)}' for w, v in rescue.items()) + f".  **Reading: {reading}** (TEST-D lead of B over C-ens = {LEAD_TESTD} pp)\n")
    # ---- additional descriptive conditions: lower widths and the theta / chain-state split
    L.append('**Additional descriptive conditions (c8 gains over base, pp; NOT in the fit of H17a)**\n\n| condition | what is perturbed | gain | gain with first draw only |\n|---|---|---|---|'); J['split_th_x'] = {}
    for c, what in (('Bw0.001', 'Laplace x0.001'), ('Bw0.01', 'Laplace x0.01'), ('Bw0.1', 'Laplace x0.1'), ('C1', 'iso sigma_C, theta + chain state'), ('C1th', 'iso sigma_C, theta only (chain state of the centre)'), ('C1x', 'iso sigma_C, chain state only (centre theta)'), ('D1', 'iso sigma_C around R1, theta + chain state'), ('D1th', 'D1 theta only'), ('D1x', 'D1 chain state only')):
        if c not in conds: continue
        g = sel(c) - base_of(c); g1 = sel(c, k2=False) - base_of(c); J['split_th_x'][c] = dict(gain=bt.ci(g), gain_first_draw=bt.ci(g1)); L.append(f"| {c} | {what} | {fmt(J['split_th_x'][c]['gain'])} | {fmt(J['split_th_x'][c]['gain_first_draw'])} |")
    # ---- continuous secondary metric
    L.append('\n**Secondary continuous metric** (min(min tip distance, 0.5 m); improvement in mm, positive = closer; mean difference with 95% CI and z = mean/SE; read only when the success verdict is "inconclusive")\n\n| contrast | improvement (mm) | z |\n|---|---|---|'); J['continuous'] = {}
    def cont(nm, x, y):
        d = (y - x) * 1000.0; z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 and d.std() > 0 else float('nan'); b = np.percentile(d[bt.idx].mean(1), [2.5, 97.5]); J['continuous'][nm] = dict(mean=float(d.mean()), lo=float(b[0]), hi=float(b[1]), z=float(z)); L.append(f'| {nm} | {d.mean():+.1f} [{b[0]:+.1f}, {b[1]:+.1f}] | {z:+.2f} |')
    dm = lambda nm, pool='c8', **kw: sel(nm, pool, mode='dist', **kw)
    for nm, x, y in (('Bw1 vs A', dm('A'), dm('Bw1')), ('C1 vs A', dm('A'), dm('C1')), ('D1 vs R1', dm('R1'), dm('D1')), ('Lb vs L0', dm('L0'), dm('Lb')), ('C1 vs Bw1', dm('Bw1'), dm('C1')), ('Bw1(c11) vs Fm', dm('Fm', 'c11'), dm('Bw1', 'c11', k2=False)), ('Bw2 vs Bw0.1', dm('Bw0.1'), dm('Bw2'))): cont(nm, x, y)
    # ---- unique candidates
    L.append('\n**Candidate diversity** (pool c11 / restart conditions: number of unique candidates; sensitivity on episodes whose pools of both contrast arms have no duplicates)\n\n| condition | mean unique candidates in the pool | episodes with a duplicate |\n|---|---|---|'); J['unique'] = {}
    dup = {}
    for c in ('Bw1', 'C1', 'D1', 'Lb', 'F', 'Fm'):
        u = np.array([len(set(r['conds'][c]['pool'])) for r in recs]); dup[c] = u < np.array([len(r['conds'][c]['pool']) for r in recs]); J['unique'][c] = dict(mean_unique=float(u.mean()), frac_with_duplicate=float(dup[c].mean())); L.append(f"| {c} | {u.mean():.2f} / {len(recs[0]['conds'][c]['pool'])} | {100*dup[c].mean():.1f} % |")
    keep = ~(dup['Bw1'] | dup['Fm'])
    if keep.sum() > 20: bs = Boot(int(keep.sum())); J['unique']['H17e_unique_only'] = dict(n=int(keep.sum()), Bw1c11_minus_Fm=bs.ci((B11 - Fm)[keep])); L.append(f"\nH17e contrast on the {int(keep.sum())} episodes with no duplicate in either pool: Bw1(c11) - Fm {fmt(J['unique']['H17e_unique_only']['Bw1c11_minus_Fm'])} (all episodes: {fmt(ciq)}).")
    # ---- aggregator sensitivity (c8 and c11)
    L.append('\n## 5. Aggregator sensitivity (descriptive; gain over base, pp)\n\n| condition | pool | ' + ' | '.join(AGGS) + ' |\n|---|---|' + '---|' * len(AGGS)); J['agg'] = {}
    for c in ('Bw0.1', 'Bw1', 'Bw2', 'C1', 'C2', 'D1', 'E1', 'E2', 'Lb', 'F', 'Fm'):
        for p in ('c8', 'c11'):
            if p == 'c11' and c not in ('Bw1', 'C1', 'D1', 'Lb', 'F', 'Fm'): continue
            row = []
            for ag in AGGS:
                g = sel(c, p, agg=ag) - base_of(c); row.append(f'{np.nanmean(g)*100:+.1f}'); J['agg'].setdefault(f'{c}/{p}', {})[ag] = float(np.nanmean(g) * 100)
            L.append(f'| {c} | {p} | ' + ' | '.join(row) + ' |')
    # ---- checks and cost
    okk = np.array([r['inst'].sum() == 0 for r in recs]); ex = np.concatenate([r['inst'] > 0 for r in recs]); J['checks'] = dict(frac_episodes_with_inst_exec=float(1 - okk.mean()), frac_executions_inst=float(ex.mean()), ceiling_c8=float(np.mean([max(r['succ'][r['C8'][cn]].max() for cn in ('R0',)) for r in recs])), n_cands_mean=float(np.mean([len(r['cands']) for r in recs])))
    cpu = np.array([r['cpu']['total'] for r in recs]); cd = {c: np.mean([r['cpu']['conds'][c]['plan'] + r['cpu']['conds'][c]['score'] for r in recs]) for c in conds}
    J['cpu'] = dict(total_per_episode_mean=float(cpu.mean()), total_median=float(np.median(cpu)), total_sum_s=float(cpu.sum()), fit=float(np.mean([r['cpu']['fit'] for r in recs])), stage1_centres=float(np.mean([r['cpu']['stage1_centres'] for r in recs])), exec=float(np.mean([r['cpu']['exec'] for r in recs])), exec_streams=float(np.mean([r['cpu'].get('exec_streams', 0) for r in recs])), per_condition_plan_plus_score=cd)
    L.append(f"\n## 6. Checks and CPU\n\nexecutions with MuJoCo instability on the true plant: {100*J['checks']['frac_executions_inst']:.2f}% of executions; CPU per episode mean {cpu.mean():.0f} s (median {np.median(cpu):.0f}), total {cpu.sum()/3600:.2f} CPU-h; fit {J['cpu']['fit']:.0f} s, centre stage-1 {J['cpu']['stage1_centres']:.0f} s, executions {J['cpu']['exec']:.0f} s, extra-stream executions {J['cpu']['exec_streams']:.0f} s; per-condition plan+score CPU (s): " + ', '.join(f'{c} {v:.1f}' for c, v in cd.items() if v > 0.5))
    if a.set == 'smoke':        # plumbing check against stored CAL results (spike15c/15d): base episodes and the exactly reproducible parts
        refs = json.load(open(os.path.join(ROOT, '.scratch/s15c/refs_cal.json'))); Bc = pickle.load(open(os.path.join(ROOT, '.scratch/s15c/B_cal.pkl'), 'rb')); Dc = pickle.load(open(os.path.join(ROOT, '.scratch/s15d/D_LAP_cal.pkl'), 'rb')); cls = pickle.load(open(os.path.join(ROOT, '.scratch/s15d/cls_cal.pkl'), 'rb')); chk = []
        for i, r in enumerate(recs):
            sd = used[i]; j = SEEDS['smoke'].index(sd); b = Bc['res'][j]; d = Dc['res'][j]
            chk.append(dict(seed=sd, A_vs_R0ref=float(A[i]) == float(refs['adapt3_full']['success'][j]), R1_vs_R1ref=float(R1[i]) == float(refs['R1']['success'][j]), R0_center_exact=float(np.abs(r['cen']['R0'] - cls['res'][j]['center']).max()), lap_exact=float(np.abs(r['lap_w1'] - cls['res'][j]['lap'][:3]).max()),
                            Bw1_first8_S_exact=float(np.abs(np.asarray(r['conds']['Bw1']['S'])[:8] - d['S'][:8, :4]).max()), L0_vs_stored_Lens=float(L0[i]) == float(b['succ'][b['base']])))
        J['smoke_checks'] = chk; L.append('\n## 7. Plumbing checks against stored CAL results (smoke only)\n\n' + '\n'.join(str(c) for c in chk))
    json.dump(J, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); open(os.path.join(out, 'table.md'), 'w').write('\n'.join(L)); print('\n'.join(L)); print(f'\n[written to {out}]')
if __name__ == '__main__': main()
