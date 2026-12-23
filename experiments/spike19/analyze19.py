"""spike19 offline analysis (pure numpy on the per-episode pickles .scratch/s19/ep/<tag>_<seed>.pkl). Rules: the pre-specified rule card v11 (not part of this repository; only the sha256 of the card and of the
input files is published, results/spike19/lock.json). WRITTEN BEFORE ANY RESULT OF THE FRESH SEEDS EXISTS.
usage: analyze19.py <tag> <set: new|smoke> [--n N --out DIR] [--block 50] [--final] [--selftest]
Seeds: the first N seeds of the set (default: the largest multiple of --block that is fully decided; 'decided' = a pickle or an .err.json exists). Seeds with an .err.json are EXCLUDED FROM EVERY CONDITION and listed;
  more than 5 % excluded -> everything descriptive and flagged STOP. N_used < 640 (80 % of the planned 800) -> everything descriptive (card, stopping rule).
Output: results/spike19 (summary.json, table.md) is written only for set=new WITHOUT --n and WITHOUT --out, and only when all 800 seeds are decided or (--final) the run stopped at a complete block (CPU cap); an existing summary.json is NEVER overwritten.
  Any --n needs --out (preliminary output); everything else goes to .scratch/s19/prelim_out (new) or smoke_out (smoke).
Bootstrap: 20000 paired resamples over episodes, one shared resample index for every contrast (rng 19), percentile intervals; one-sided p = share of resampled means on the wrong side of the threshold (floor 1/(B+1)); Holm over the six confirmatory tests (H19a, H19b, H19c, H19e, H19f, H19h; H19d is descriptive).
Conventions: S = min tip distance (m) in the closed-loop model, clipped at 1.0, LOWER = BETTER. Outcome of a rule = real-plant success (0/1) of the candidate it selects. c8 = the 8 stage-1 candidates of the centre (only the scoring rule changes);
c11 = c8 + the 3 member-own-best candidates (FM, LM). Selection rules: 'cen' = argmin of the centre score; 'hit06' = -(share of the models with S < 0.06) + 1e-3 mean S (first index on ties); 'max' = max S + 1e-3 mean S; 'mean'."""
import sys, os, json, pickle, argparse, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..')); EPD = os.path.join(ROOT, '.scratch/s19/ep'); RES = os.path.join(ROOT, 'results/spike19'); OFFICIAL = RES
N_FULL, N_MIN_CONFIRM, BLOCK = 800, 640, 50                              # fixed in the card: 800 seeds; confirmatory verdicts need N_used >= 640 and <= 5 % excluded
SEEDS = dict(new=list(range(710000, 710800)), smoke=list(range(1000, 1005)), cal=list(range(1000, 1050)) + list(range(2000, 2150)))
NAN3 = (float('nan'),) * 3
MARGIN = dict(curse_R0=0.03, curse_R1=0.02, spec=0.02, share=0.5, avg=3.0, retain=0.5, rule_vs_pop4=4.0)          # fixed in the card
# ------------------------------------------------------------------------------------------------ selection
def _key(S, agg):
    if agg == 'mean': return S.mean(1)
    if agg == 'cmean': return np.minimum(S, 0.2).mean(1)
    if agg == 'max': return S.max(1) + 1e-3 * S.mean(1)
    if agg.startswith('hit'): return -(S < float(agg[3:]) / 100).mean(1) + 1e-3 * S.mean(1)
    raise ValueError(agg)
def argsel(S, agg, ok=None):
    """index of the selected row of S (n_cand x n_models); ok = boolean mask of allowed rows (None = all; if no row is allowed the unrestricted choice is returned, second value False)"""
    key = S[:, 0].copy() if agg == 'cen' else _key(S, agg)
    if ok is not None and ok.any():
        key = np.where(ok, key, np.inf); return int(np.argmin(key)), True
    return int(np.argmin(key)), ok is None
def pick(rec, name, pool, agg, cols=None, ok=None):
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0); ids = np.asarray(c['pool']); n8 = c['n8']
    if pool == 'c8': S, ids = S[:n8], ids[:n8]
    if cols is not None: S = S[:, cols]
    j, _ = argsel(S, agg, None if ok is None else ok[:len(ids)]); return int(ids[j])
def succ(rec, i): return float(rec['succ'][i])
def flags(rec, name, cols, kind='warn'):
    """per-candidate flag (pool rows) = any scoring cell in `cols` flagged: kind 'warn' = unstable MuJoCo warning or clock reset or non-finite; 'clip' = raw score >= 1.0 (also true misses)"""
    c = rec['conds'][name]
    F = (np.asarray(c['W']) > 0) | np.asarray(c['R'], bool) | np.asarray(c['NF'], bool) if kind == 'warn' else (np.asarray(c['Sraw'], float) >= 1.0)
    return F[:, cols].any(1)
# ------------------------------------------------------------------------------------------------ bootstrap
class Boot:
    def __init__(self, n, B=20000): self.n = n; self.B = B; self.idx = np.random.default_rng(19).integers(0, n, (B, n))
    def m(self, x): return np.asarray(x, float)[self.idx].mean(1)
    def ci(self, x, lev=95, scale=100.0):
        x = np.asarray(x, float)
        if np.isnan(x).any(): return NAN3
        b = self.m(x) * scale; a = (100 - lev) / 2; return float(scale * x.mean()), float(np.percentile(b, a)), float(np.percentile(b, 100 - a))
    def p_le(self, x, thr, scale=100.0):
        x = np.asarray(x, float); return 1.0 if np.isnan(x).any() else max(float((self.m(x) * scale <= thr).mean()), 1 / (self.B + 1))      # one-sided p for H0: effect <= thr
    def p_two(self, x, scale=100.0):
        x = np.asarray(x, float)
        if np.isnan(x).any(): return 1.0
        b = self.m(x) * scale; return min(1.0, 2 * max(min(float((b <= 0).mean()), float((b >= 0).mean())), 1 / (self.B + 1)))
    def ratio(self, xn, xd, lev=95):
        xn, xd = np.asarray(xn, float), np.asarray(xd, float)
        if np.isnan(xn).any() or np.isnan(xd).any() or abs(xd.mean()) < 1e-12: return NAN3
        a = (100 - lev) / 2; r = self.m(xn) / np.where(np.abs(self.m(xd)) < 1e-9, np.nan, self.m(xd)); return float(xn.mean() / xd.mean()), float(np.nanpercentile(r, a)), float(np.nanpercentile(r, 100 - a))
def fmt(t, d=1): return 'n/a' if np.isnan(t[0]) else f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
def lvl(t): return 'n/a' if np.isnan(t[0]) else f'{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]'
def holm(p):
    order = sorted(p, key=p.get); adj = {}; run = 0.0
    for i, k in enumerate(order): run = max(run, min(1.0, (len(p) - i) * p[k])); adj[k] = run
    return adj
# ------------------------------------------------------------------------------------------------ curse measure (definition of an earlier post hoc analysis)
def curse(rec, base, indep, cols=(1, 2, 3)):
    """selected = argmin of the CENTRE score of the c8 pool of `base`; independent models = columns `cols` of condition `indep` (same 8 candidates, never used by that selection).
    gap(c) = mean independent score - centre score (positive = the centre model flatters the candidate); excess = gap(selected) - mean_c gap(c). Returns (excess, gap_sel, gap_avg) in metres."""
    cb, ci = rec['conds'][base], rec['conds'][indep]; n8 = cb['n8']; assert list(cb['pool'][:n8]) == list(ci['pool'][:n8]), (base, indep)
    cen = np.minimum(np.asarray(cb['S'], float)[:n8, 0], 1.0); ind = np.minimum(np.asarray(ci['S'], float)[:n8][:, list(cols)], 1.0).mean(1); j = int(np.argmin(cen)); gap = ind - cen
    return float(gap[j] - gap.mean()), float(gap[j]), float(gap.mean())
# ------------------------------------------------------------------------------------------------ held-out single-model rules (selection never uses the centre model)
FAMS = {'w01': ('FMs', 'FMs.k2', 'FMs.k3'), 'w1': ('FM', 'FM.k2', 'FM.k3')}          # held-out member families: Laplace x0.1 (nearly centre-accurate; primary) and x1 (the C-ens width)
def held_out_S(rec, fam='w01'):
    """the 3 independent member draws of a family: each an (8, 3) array of member scores of the c8 pool (columns 1..3; column 0 is the centre model and is not used)"""
    return [np.minimum(np.asarray(rec['conds'][nm]['S'], float)[:8, 1:4], 1.0) for nm in FAMS[fam]]
def sh_values(rec, k, with_centre=False, fam='w01'):
    """mean real success of the picks made with k held-out member models (hit06; k = 1 is argmin of that model's score): every k-subset inside a draw for k <= 3, 3 draws x 'one more member of another draw' for k = 4, pairs / all of the draws for k = 6 / 9;
    with_centre adds the centre column to every subset (k = 3 and with_centre = the FM rule on that draw)"""
    import itertools
    D = held_out_S(rec, fam); ids = np.asarray(rec['conds']['FM']['pool'])[:8]; cen = np.minimum(np.asarray(rec['conds']['FM']['S'], float)[:8, :1], 1.0)
    if k <= 3: mats = [D[d][:, list(c)] for d in range(3) for c in itertools.combinations(range(3), k)]
    elif k == 4: mats = [np.hstack([D[a], D[b][:, [c]]]) for a in range(3) for b in range(3) if b != a for c in range(3)]
    elif k == 6: mats = [np.hstack([D[a], D[b]]) for a, b in itertools.combinations(range(3), 2)]
    elif k == 9: mats = [np.hstack(D)]
    else: raise ValueError(k)
    out = []
    for M in mats:
        S = np.hstack([cen, M]) if with_centre else M; j, _ = argsel(S, 'hit06'); out.append(succ(rec, ids[j]))
    return float(np.mean(out))
def curse_heldout(rec, fam='w01', indep='FM.k2', cols=(1, 2, 3)):
    """the same excess optimism as curse(), but the candidate is selected by ONE held-out member model (not by the centre): gap(c) = mean score on the independent set - score in the selecting model; excess = gap(selected) - mean_c gap(c);
    averaged over the 3 members of the first draw of the family"""
    ind = np.minimum(np.asarray(rec['conds'][indep]['S'], float)[:8][:, list(cols)], 1.0).mean(1); out = []
    for c in range(3):
        sel = held_out_S(rec, fam)[0][:, c]; j = int(np.argmin(sel)); gap = ind - sel; out.append(gap[j] - gap.mean())
    return float(np.mean(out))
# ------------------------------------------------------------------------------------------------ pre-written explanation table (exhaustive; the card lists the same rows)
def explain(a_opt, spec_ok, c, h, d, g3_half):
    """a_opt: H19a replicated; spec_ok: specificity gate met; c: H19c in {'degenerate','one>=half','one<half','inconclusive'}; h: H19h supported (three held-out models gain > 3 pp more than one);
    d: H19d descriptive label in {'retained','contaminated','inconclusive'}; g3_half: THREE held-out models recover at least half of the multi-model gain (D3 = SH3 - 0.5 FM8 - 0.5 FS has a 95% CI lower bound > 0; descriptive).
    Every combination returns (row, sentence). Rows: E5 no multi-model gain; E1 exploitation supported; E7 one model recovers half but optimism / specificity missing; E2 averaging supported (needs g3_half);
    E8 neither; E9 gain rises with the number of models (also: averaging pattern but three models do not recover half); E3 nothing resolved."""
    miss = ([] if a_opt else ['the selection optimism did not replicate']) + ([] if spec_ok else ['the optimism is not specific to selecting with the centre model (gate not met)'])
    if c == 'degenerate': row, t = 'E5', 'No multi-model gain on these seeds (the FM8 - FS CI lower bound is <= 0; the rule effect did not replicate): report that first; no mechanism sentence.'
    elif c == 'one>=half' and not miss: row, t = 'E1', 'Supported by pre-registered tests: the centre-only pick is optimistic on independent models (replicated), that optimism is specific to selecting with the centre model, and ONE held-out near-centre model recovers at least half of the multi-model gain. Write "model exploitation of the centre model is supported by a pre-registered test", not "proved".'
    elif c == 'one>=half': row, t = 'E7', 'ONE held-out near-centre model recovers at least half of the multi-model gain, but ' + ' and '.join(miss) + ': write only that a single held-out model recovers at least half; do not write "model exploitation" or "optimiser\'s curse replicated".'
    elif c == 'one<half' and h and g3_half: row, t = 'E2', 'Averaging reading supported: ONE held-out near-centre model recovers less than half of the multi-model gain, THREE held-out models gain at least 3 pp more than one, and THREE recover at least half of the multi-model gain. Write "the gain comes from averaging the score over several models"; do not write model exploitation.'
    elif c == 'one<half' and h: row, t = 'E9', 'The gain rises with the number of held-out models (THREE exceed ONE by more than 3 pp) and ONE recovers less than half, but THREE also do not recover half of the multi-model gain: write "the gain rises with the number of models, but held-out models alone do not recover it"; do not write "comes from averaging" and do not write model exploitation.'
    elif c == 'one<half': row, t = 'E8', 'ONE held-out model recovers less than half and three do not gain 3 pp more either: neither reading explains the gain (it may need the centre model or the larger pool); no mechanism sentence.'
    elif h: row, t = 'E9', 'The gain rises with the number of held-out models (THREE exceed ONE by more than 3 pp), but whether ONE recovers half is unresolved: write "the gain rises with the number of models"; do not attribute it to model exploitation.'
    else: row, t = 'E3', 'Neither reading is supported (one-versus-half unresolved and no rise with the number of models): report numbers and intervals; no mechanism sentence.'
    t += f' Status: selection optimism {"replicated" if a_opt else "NOT replicated"} (expected by construction, not itself evidence of exploitation); centre-specificity gate {"met" if spec_ok else "not met"}.'
    t += {'retained': ' Scoring-stage instability (descriptive): the gain is retained after symmetric removal of flagged candidates (search-stage warnings not covered).', 'contaminated': ' Scoring-stage instability (descriptive): the gain falls after removing flagged candidates; every confirmatory sentence above must carry this caveat (the rejection of unstable candidates may itself be a real robustness benefit).', 'inconclusive': ' Scoring-stage instability (descriptive): inconclusive.'}[d]
    return row, t
def selftest():
    import itertools; n = 0; rows = {}
    for a_, sp, c, h, d, g3 in itertools.product((True, False), (True, False), ('degenerate', 'one>=half', 'one<half', 'inconclusive'), (True, False), ('retained', 'contaminated', 'inconclusive'), (True, False)):
        r, t = explain(a_, sp, c, h, d, g3); assert r and t; rows.setdefault(r, 0); rows[r] += 1; n += 1
    print(f'explain(): {n} combinations, all return a row; rows: {rows}')
# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('tag', nargs='?'); ap.add_argument('set', nargs='?'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--block', type=int, default=50); ap.add_argument('--out', default=None); ap.add_argument('--final', action='store_true'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    allseeds = SEEDS[a.set]; have = 0
    pk = lambda s: os.path.join(EPD, f'{a.tag}_{s}.pkl'); er = lambda s: os.path.join(EPD, f'{a.tag}_{s}.err.json')
    while have < len(allseeds) and (os.path.exists(pk(allseeds[have])) or os.path.exists(er(allseeds[have]))): have += 1
    n_plan = a.n or (have // a.block) * a.block or have; assert 0 < n_plan <= have, f'only {have} decided episodes'
    used = [s for s in allseeds[:n_plan] if os.path.exists(pk(s))]; excl = [s for s in allseeds[:n_plan] if not os.path.exists(pk(s))]; n = len(used); recs = [pickle.load(open(pk(s), 'rb')) for s in used]
    # official output: only for set=new, no --n and no --out, and either all 800 seeds decided or (--final) a stop at the last complete block (CPU cap); the number of seeds is never chosen by the analyst
    official_default = a.set == 'new' and not a.n and not a.out and (n_plan == N_FULL or (a.final and n_plan == have and have % BLOCK == 0))
    if a.set == 'new' and a.n and not a.out: sys.exit('refuse: --n with set=new needs --out (preliminary output); the official analysis takes every decided seed')
    out = a.out or (OFFICIAL if official_default else os.path.join(ROOT, '.scratch/s19', 'prelim_out' if a.set == 'new' else 'smoke_out')); official = os.path.abspath(out) == os.path.abspath(OFFICIAL) or os.path.abspath(out).startswith(os.path.abspath(OFFICIAL) + os.sep)
    if official:
        if not official_default: sys.exit(f'refuse: results/spike19 is written only for set=new, without --n / --out, with all {N_FULL} seeds decided or --final at a complete block (set={a.set}, N_planned={n_plan}, decided={have})')
        if os.path.exists(os.path.join(out, 'summary.json')): sys.exit(f'refuse: {out}/summary.json exists and is never overwritten')
    os.makedirs(out, exist_ok=True)
    excl_frac = len(excl) / n_plan; stop_flag = excl_frac > 0.05; confirm = (n >= N_MIN_CONFIRM) and not stop_flag; DESC = '' if confirm else '[DESCRIPTIVE ONLY] '
    bt = Boot(n); J = dict(n_used=n, n_planned=n_plan, tag=a.tag, set=a.set, seeds=[used[0], used[-1]], excluded_seeds=excl, excluded_fraction=excl_frac, confirmatory=bool(confirm), official_output=bool(official)); L = []
    L.append(f'# spike19 results (tag {a.tag}, set {a.set}, N_planned {n_plan}, N_used {n}, bootstrap 20000 paired, rng 19)\n')
    L.append(f'Excluded seeds (excluded from EVERY condition): {len(excl)} ({100*excl_frac:.1f} %) {excl}' + ('  **STOP: more than 5 % excluded; all verdicts below are descriptive**' if stop_flag else ''))
    L.append(f'Confirmatory verdicts allowed (N_used >= {N_MIN_CONFIRM} and exclusion <= 5 %): **{confirm}**' + ('' if confirm else '  -> every verdict below is DESCRIPTIVE (card stopping rules).') + '\n')
    errs = [(sd, json.load(open(er(sd))).get('error'), round(json.load(open(er(sd))).get('cpu_s', 0))) for sd in excl if os.path.exists(er(sd))]; J['excluded_errors'] = errs
    if errs: L.append('Errors of the excluded seeds (seed, error, CPU s spent) -- check whether the exclusions are random (e.g. degenerate R0 fits): ' + '; '.join(f'{a_} {b_} {c_}s' for a_, b_, c_ in errs) + '\n')
    X = {}                                                                   # per-episode outcome arrays
    P = lambda f: np.array([f(r) for r in recs], float)
    X['FS'] = P(lambda r: succ(r, pick(r, 'FS', 'c8', 'cen'))); X['FM'] = P(lambda r: succ(r, pick(r, 'FM', 'c11', 'hit06'))); X['FM8'] = P(lambda r: succ(r, pick(r, 'FM', 'c8', 'hit06')))
    X['LS'] = P(lambda r: succ(r, pick(r, 'LS', 'c8', 'cen'))); X['LM'] = P(lambda r: succ(r, pick(r, 'LM', 'c11', 'max'))); X['LM8'] = P(lambda r: succ(r, pick(r, 'LM', 'c8', 'max')))
    X['LMh'] = P(lambda r: succ(r, pick(r, 'LM', 'c11', 'hit06'))); X['FMmax'] = P(lambda r: succ(r, pick(r, 'FM', 'c11', 'max'))); X['FMmean'] = P(lambda r: succ(r, pick(r, 'FM', 'c11', 'mean')))
    X['FSold'] = P(lambda r: r['fs_old']['success']); X['FSpop4'] = P(lambda r: succ(r, pick(r, 'FSpop4', 'c8', 'cen'))); X['FSrst4'] = P(lambda r: succ(r, pick(r, 'FSrst4', 'c8', 'cen')))
    X['FSx4'] = P(lambda r: succ(r, pick(r, 'FSx4', 'c11', 'cen'))); X['FMx4'] = P(lambda r: succ(r, pick(r, 'FMx4', 'c11', 'hit06'))); X['FMpop4'] = P(lambda r: succ(r, pick(r, 'FMpop4', 'c8', 'hit06'))); X['FSps2'] = P(lambda r: succ(r, r['conds']['FSps2']['pool'][0])); X['LSps2'] = P(lambda r: succ(r, r['conds']['LSps2']['pool'][0]))
    X['R1'] = P(lambda r: succ(r, pick(r, 'R1', 'c8', 'cen')))
    X['SH1'] = P(lambda r: sh_values(r, 1)); X['SH3'] = P(lambda r: sh_values(r, 3)); X['SH1w1'] = P(lambda r: sh_values(r, 1, fam='w1')); X['SH3w1'] = P(lambda r: sh_values(r, 3, fam='w1'))
    # ================================================================ 1. levels
    L.append('## 1. Success of the selected candidate (%, 95% CI)\n\n| rule | definition | success |\n|---|---|---|'); J['levels'] = {}
    DEF = dict(FS='R0 retuned at dt/4, centre score only, c8', FM='C-ens: FS centre + 3 Laplace members, c11, hit06', FM8='same, c8 pool', LS='L-ens: learned centre, centre score only, c8', LM='B: learned centre + 3 nets, c11, max', LM8='same, c8 pool', LMh='LM with hit06 (common aggregator)',
               FMmax='FM with max', FMmean='FM with mean', FSold='R0 tuned at dt/2 (the paper configuration), ordinary episode', FSpop4='FS, CMA-ES population x4', FSrst4='FS, CMA-ES restarts x4', FSx4='FS + 3 more complete plannings (other CMA seeds), c11, centre score only (CPU-matched; spike17a F)', FMx4='the same 11 candidates scored FM-style (spike17a Fm)', FMpop4='pop4 candidates, scored FM-style (c8-type pool)',
               FSps2='FS with another planner seed', LSps2='LS with another planner seed', R1='true parameters, centre score only, c8', SH1='ONE held-out small (x0.1) Laplace member, no centre, c8 (mean of the 9 members)', SH3='THREE held-out small members of one draw, no centre, hit06, c8 (mean of 3 draws)', SH1w1='ONE held-out member of the C-ens width (x1), c8', SH3w1='three held-out members of the C-ens width, no centre, c8')
    for k, v in X.items(): J['levels'][k] = bt.ci(v); L.append(f'| {k} | {DEF[k]} | {lvl(J["levels"][k])} |')
    # ================================================================ 2. the 2x2 (replication)
    cell = lambda x, y: bt.ci(x - y); R_c = X['FM'] - X['FS']; R_l = X['LM'] - X['LS']; E_s = X['LS'] - X['FS']; E_m = X['LM'] - X['FM']
    J['twobytwo'] = dict(rule_on_fitted=bt.ci(R_c), rule_on_learned=bt.ci(R_l), estimator_without_rule=bt.ci(E_s), estimator_with_rule=bt.ci(E_m), rule_main=bt.ci((R_c + R_l) / 2), estimator_main=bt.ci((E_s + E_m) / 2), interaction=bt.ci(R_l - R_c),
                         FM_minus_LS=bt.ci(X['FM'] - X['LS']), LM_minus_FM=bt.ci(X['LM'] - X['FM']), sens_LMh_minus_FM=bt.ci(X['LMh'] - X['FM']), sens_FS_old_rule=bt.ci(X['FM'] - X['FSold']), sens_FS_old_estimator=bt.ci(X['LS'] - X['FSold']))
    L.append('\n## 2. The 2x2 (replication of spike15/17a/TEST-C/D on fresh seeds; pp [95% CI]). Rule = single estimate -> multi-model scoring (FM, LM as defined in the card); estimator = fitted -> learned\n\n| contrast | pp |\n|---|---|')
    for k, v in J['twobytwo'].items(): L.append(f'| {k} | {fmt(v)} |')
    # ================================================================ 3. confirmatory family
    pv = {}; L.append(f'\n## 3. Pre-registered hypotheses (v11 card) {DESC}\n')
    # H19a / H19b : selection optimism (winner's curse) of the centre-only rule -- replication of the post hoc finding; expected to be positive by construction
    cR0 = P(lambda r: curse(r, 'FS', 'FM.k2')[0]); cR1 = P(lambda r: curse(r, 'R1', 'R1i1.k2')[0]); gR0 = P(lambda r: curse(r, 'FS', 'FM.k2')[1]); aR0 = P(lambda r: curse(r, 'FS', 'FM.k2')[2]); gR1 = P(lambda r: curse(r, 'R1', 'R1i1.k2')[1]); aR1 = P(lambda r: curse(r, 'R1', 'R1i1.k2')[2])
    ci_c0, ci_c1 = bt.ci(cR0, 95, 1.0), bt.ci(cR1, 95, 1.0); pv['H19a'] = bt.p_le(cR0, MARGIN['curse_R0'], 1.0); pv['H19b'] = bt.p_le(cR1, MARGIN['curse_R1'], 1.0)
    J['curse'] = dict(R0_excess_m=ci_c0, R0_gap_selected=bt.ci(gR0, 95, 1.0), R0_gap_average=bt.ci(aR0, 95, 1.0), R1_excess_m=ci_c1, R1_gap_selected=bt.ci(gR1, 95, 1.0), R1_gap_average=bt.ci(aR1, 95, 1.0))
    sens = {}
    for nm, (b, ind) in {'R0|FM.k3': ('FS', 'FM.k3'), 'R0|FM (k0)': ('FS', 'FM'), 'R1|R1i1.k0 (learned-size, other draw)': ('R1', 'R1i1.k0'), 'R1|R1i2.k2 (Laplace-size)': ('R1', 'R1i2.k2'), 'R1|R1i2.k0 (Laplace-size)': ('R1', 'R1i2.k0')}.items(): sens[nm] = bt.ci(P(lambda r: curse(r, b, ind)[0]), 95, 1.0)
    J['curse_sens'] = sens
    L.append(f'**H19a (selection optimism = winner\'s curse, R0 centre)**: excess optimism of the centre-only pick on independent Laplace members (FM.k2) = {fmt(ci_c0, 3)} m; prior (MECH, post hoc) +0.075. Replicated if the 95% CI lower bound > +{MARGIN["curse_R0"]} m and Holm p < 0.05. raw p {pv["H19a"]:.4f}. Expected to be positive by construction (a minimum over noisy scores); it is NOT by itself evidence of model exploitation.')
    L.append(f'**H19b (selection optimism, true-parameter centre)**: same, centre R1, independent members R1i1.k2 (spike17a D1.k2 family) = {fmt(ci_c1, 3)} m; prior +0.054 [+0.046, +0.062]. Replicated if lower bound > +{MARGIN["curse_R1"]} m and Holm p < 0.05. raw p {pv["H19b"]:.4f}')
    L.append('Sensitivity (m): ' + '; '.join(f'{k} {fmt(v, 3)}' for k, v in sens.items()))
    # specificity gate (wording gate for "model exploitation"; no hypothesis claim)
    eh = P(lambda r: curse_heldout(r)); spec = cR0 - eh; ci_spec = bt.ci(spec, 95, 1.0); spec_ok = ci_spec[1] > MARGIN['spec']
    J['curse_specific'] = dict(excess_centre_selected=ci_c0, excess_heldout_selected=bt.ci(eh, 95, 1.0), specificity=ci_spec, gate_m=MARGIN['spec'], gate_met=bool(spec_ok))
    L.append(f'**Specificity gate for the words "model exploitation"** (not a Holm test; it only licenses wording): optimism of the pick made by the CENTRE {fmt(ci_c0, 3)} m, by ONE held-out small member (same independent set) {fmt(J["curse_specific"]["excess_heldout_selected"], 3)} m; difference (centre - held-out) {fmt(ci_spec, 3)} m. Gate met if the 95% CI lower bound > +{MARGIN["spec"]} m: **{spec_ok}**. (MECH: -0.000 [-0.012, +0.012], i.e. not met.)')
    # H19c : does ONE held-out near-centre model recover at least half of the multi-model gain (FM8 - FS)?  two-sided
    G_FM8 = X['FM8'] - X['FS']; G1 = X['SH1'] - X['FS']; G3 = X['SH3'] - X['FS']; Dp = X['SH1'] - MARGIN['share'] * X['FM8'] - (1 - MARGIN['share']) * X['FS']
    ci_Gf, ci_G1, ci_G3, ci_D = bt.ci(G_FM8), bt.ci(G1), bt.ci(G3), bt.ci(Dp); pv['H19c'] = max(bt.p_two(Dp), bt.p_le(G_FM8, 0.0)); degenerate_c = not (ci_Gf[1] > 0); rho = bt.ratio(G1, G_FM8)
    J['H19c'] = dict(gain_FM8=ci_Gf, gain_one_heldout=ci_G1, gain_three_heldout=ci_G3, Dprime=ci_D, share_one_over_FM8=rho, degenerate=degenerate_c, w1_one=bt.ci(X['SH1w1'] - X['FS']), w1_three=bt.ci(X['SH3w1'] - X['FS']))
    L.append(f"**H19c (does ONE held-out, nearly centre-accurate model (Laplace x0.1, c8, no centre) recover at least half of the multi-model gain FM8 - FS?)**: G_FM8 {fmt(ci_Gf)}; G1 (one held-out) {fmt(ci_G1)}; share G1/G_FM8 {fmt(rho, 2)}; D' = (SH1 - FS) - 0.5 (FM8 - FS) {fmt(ci_D)} (two-sided; D' > 0 = at least half; D' < 0 = less than half). Premise: G_FM8 CI lower bound > 0 ({not degenerate_c}). Holm p input = max(two-sided p of D', p(G_FM8 <= 0)) = {pv['H19c']:.4f}. Descriptive: G3 (three held-out) {fmt(ci_G3)}; x1 width: one {fmt(J['H19c']['w1_one'])}, three {fmt(J['H19c']['w1_three'])}")
    L.append("  (MECH, post hoc, seen before this card: G_FM8 +8.8, G1 +1.8 [-1.6, +5.3], D' -2.6 [-5.3, +0.1]; the width x0.1 was chosen after looking at five widths; these are selected estimates and probably optimistic. The card does not assume the direction.)")
    # H19h : the several-models (averaging) reading: three held-out models gain more than one
    D3 = X['SH3'] - MARGIN['share'] * X['FM8'] - (1 - MARGIN['share']) * X['FS']; ci_D3 = bt.ci(D3); g3_half = bool(ci_D3[1] > 0); dG = X['SH3'] - X['SH1']; pv['H19h'] = bt.p_le(dG, MARGIN['avg']); ci_dG = bt.ci(dG); J['H19h'] = dict(G3_minus_G1=ci_dG, D3_three_minus_half=ci_D3, g3_half=g3_half)
    L.append(f"**H19h (averaging reading: the score of one model is noisy, so several models do better)**: G3 - G1 = SH3 - SH1 {fmt(ci_dG)} pp; supported if the 95% CI lower bound > +{MARGIN['avg']} pp (H0: <= +{MARGIN['avg']}) and Holm p < 0.05. raw p {pv['H19h']:.4f}. (MECH, post hoc, seen: +7.7 [+5.5, +9.8].) Descriptive (used only by the explanation table): D3 = SH3 - 0.5 FM8 - 0.5 FS {fmt(ci_D3)}; THREE held-out models recover at least half of FM8 - FS: {g3_half}.")
    kc = {}; L.append('\n  Number-of-models curve (c8, hit06, gain over FS in pp [95% CI]) -- descriptive; held-out = small Laplace members unless marked x1:\n\n  | models used in the selection | gain over FS |\n  |---|---|')
    for lab, f in [('centre only (FS)', lambda r: succ(r, pick(r, 'FS', 'c8', 'cen'))), ('1 held-out', lambda r: sh_values(r, 1)), ('2 held-out', lambda r: sh_values(r, 2)), ('3 held-out', lambda r: sh_values(r, 3)), ('4 held-out', lambda r: sh_values(r, 4)),
                   ('6 held-out', lambda r: sh_values(r, 6)), ('9 held-out', lambda r: sh_values(r, 9)), ('centre + 1 held-out', lambda r: sh_values(r, 1, True)), ('centre + 3 held-out', lambda r: sh_values(r, 3, True)),
                   ('1 held-out, x1', lambda r: sh_values(r, 1, fam='w1')), ('3 held-out, x1', lambda r: sh_values(r, 3, fam='w1')), ('4 held-out, x1', lambda r: sh_values(r, 4, fam='w1')), ('centre + 3 held-out, x1 (= FM8)', lambda r: sh_values(r, 3, True, fam='w1'))]:
        v = P(f); kc[lab] = bt.ci(v - X['FS']); L.append(f'  | {lab} | {fmt(kc[lab])} |')
    kk = '4 held-out minus centre + 3 (equal model count, x1)'; kc[kk] = bt.ci(P(lambda r: sh_values(r, 4, fam='w1')) - P(lambda r: sh_values(r, 3, True, fam='w1'))); L.append(f'  | {kk} | {fmt(kc[kk])} |')
    J['k_curve'] = kc
    # H19e : 2x2 replication (rule main effect minus estimator main effect = FM - LS)
    pv['H19e'] = bt.p_le(X['FM'] - X['LS'], 0.0); ci_e = bt.ci(X['FM'] - X['LS'])
    L.append(f'\n**H19e (2x2 replication, the paper\'s original definitions: FM - LS = rule main effect minus estimator main effect)** {fmt(ci_e)}; supported if the 95% CI lower bound > 0 and Holm p < 0.05. raw p {pv["H19e"]:.4f}. (prior: C-ens - L-ens +6.2 [1.0, 11.4] on TEST-D.) The two "rules" differ (Laplace members + hit06 against nets + max, each chosen on CAL), so this is a comparison of the two original methods, not a clean factor decomposition.')
    # H19f : equal compute, tested AGAINST +4 pp
    d_f = X['FM'] - X['FSpop4']; d_f2 = X['FM'] - X['FSx4']; d_f3 = X['FM'] - X['FSrst4']; T4 = MARGIN['rule_vs_pop4']; pv['H19f'] = max(bt.p_le(d_f, T4), bt.p_le(d_f2, T4), bt.p_le(d_f3, T4)); ci_f, ci_f2, ci_f3 = bt.ci(d_f), bt.ci(d_f2), bt.ci(d_f3)
    J['H19f'] = dict(FM_minus_FSpop4=ci_f, FM_minus_FSx4=ci_f2, FM_minus_FSrst4=ci_f3, FSpop4_minus_FS=bt.ci(X['FSpop4'] - X['FS']), FSrst4_minus_FS=bt.ci(X['FSrst4'] - X['FS']), FSx4_minus_FS=bt.ci(X['FSx4'] - X['FS']), FMpop4_minus_FSpop4=bt.ci(X['FMpop4'] - X['FSpop4']), FMx4_minus_FSx4=bt.ci(X['FMx4'] - X['FSx4']))
    L.append(f'\n**H19f (equal compute: none of a 4x CMA-ES population, 4x restarts (about 4x rollouts and about the CPU of FM) or 3 further complete plannings (CPU-matched), each with centre-only scoring, comes within {T4:.0f} pp of multi-model scoring)**: FM - FSpop4 {fmt(ci_f)}; FM - FSrst4 {fmt(ci_f3)}; FM - FSx4 {fmt(ci_f2)}; supported if H0: FM - baseline <= +{T4:.0f} pp is rejected for ALL THREE (Holm p, p = max of the three one-sided p). raw p {pv["H19f"]:.4f}')
    lab = {}
    for nm, d_, c95 in (('FSpop4', d_f, ci_f), ('FSrst4', d_f3, ci_f3), ('FSx4', d_f2, ci_f2)):
        c90 = bt.ci(d_, lev=90); lab[nm] = dict(ci95=c95, ci90=c90, label='caught up within 4 pp' if c90[2] < T4 else ('leads by more than 4 pp' if c95[1] > T4 else 'not determined to lead by 4 pp'))
    J['H19f_catchup'] = lab
    L.append('  Pre-registered baseline readings (per baseline; 90% CI upper bound < +4 pp = caught up; 95% CI lower bound > +4 pp = leads by more than 4 pp; otherwise not determined): ' + '; '.join(f"FM - {k}: 90% {fmt(v['ci90'])} -> {v['label']}" for k, v in lab.items()))
    L.append('  descriptive: ' + '; '.join(f'{k} {fmt(v)}' for k, v in J['H19f'].items() if k not in ('FM_minus_FSpop4', 'FM_minus_FSx4', 'FM_minus_FSrst4')))
    adj = holm(pv); J['p_raw'] = pv; J['p_holm'] = adj
    V = {}
    def verdict(k, ok): return 'SUPPORTED' if ok and adj[k] < 0.05 else 'not supported'
    V['H19a'] = verdict('H19a', ci_c0[1] > MARGIN['curse_R0']); V['H19b'] = verdict('H19b', ci_c1[1] > MARGIN['curse_R1'])
    V['H19c'] = 'degenerate' if degenerate_c else ('one>=half' if ci_D[1] > 0 and adj['H19c'] < 0.05 else ('one<half' if ci_D[2] < 0 and adj['H19c'] < 0.05 else 'inconclusive'))
    V['H19h'] = verdict('H19h', ci_dG[1] > MARGIN['avg']); V['H19e'] = verdict('H19e', ci_e[1] > 0); V['H19f'] = verdict('H19f', min(ci_f[1], ci_f2[1], ci_f3[1]) > T4)
    # H19d (DESCRIPTIVE): symmetric removal of candidates with an unstable scoring cell in the centre or any FM member, from BOTH pools
    bad = lambda r, kind='warn': flags(r, 'FM', [0, 1, 2, 3], kind)[:8]
    fsc = P(lambda r: succ(r, pick(r, 'FS', 'c8', 'cen', ok=~bad(r)))); fmc = P(lambda r: succ(r, pick(r, 'FM', 'c8', 'hit06', ok=~bad(r))))
    fsw = P(lambda r: succ(r, pick(r, 'FS', 'c8', 'cen', ok=~bad(r, 'clip')))); fmw = P(lambda r: succ(r, pick(r, 'FM', 'c8', 'hit06', ok=~bad(r, 'clip'))))
    G_raw = G_FM8; G_cl = fmc - fsc; Dret = G_cl - MARGIN['retain'] * G_raw; ci_Graw, ci_Gcl, ci_Dret, ci_Gclip = bt.ci(G_raw), bt.ci(G_cl), bt.ci(Dret), bt.ci(fmw - fsw)
    S8 = lambda r: np.minimum(np.asarray(r['conds']['FM']['S'], float), 1.0)[:8]; jf = [int(np.argmin(S8(r)[:, 0])) for r in recs]; jm = [argsel(S8(r), 'hit06')[0] for r in recs]
    p_fs_flag = float(np.mean([flags(r, 'FM', [1, 2, 3], 'warn')[:8][j] for r, j in zip(recs, jf)])); p_fm_flag = float(np.mean([flags(r, 'FM', [0, 1, 2, 3], 'warn')[:8][j] for r, j in zip(recs, jm)]))
    p_fs_chg = float(np.mean([pick(r, 'FS', 'c8', 'cen', ok=~bad(r)) != pick(r, 'FS', 'c8', 'cen') for r in recs])); p_fm_chg = float(np.mean([pick(r, 'FM', 'c8', 'hit06', ok=~bad(r)) != pick(r, 'FM', 'c8', 'hit06') for r in recs]))
    d_lab = 'retained' if (ci_Graw[1] > 0 and ci_Gcl[1] > 0 and ci_Dret[1] > 0) else ('contaminated' if (ci_Graw[1] > 0 and ci_Gcl[1] <= 0 <= ci_Gcl[2] and ci_Gcl[0] < MARGIN['retain'] * ci_Graw[0]) else 'inconclusive')
    J['H19d_descriptive'] = dict(label=d_lab, gain_raw=ci_Graw, gain_clean=ci_Gcl, D_retention=ci_Dret, gain_clean_clipflag=ci_Gclip, share_FSpick_flagged_in_FM_members=p_fs_flag, share_FMpick_flagged=p_fm_flag, share_FS_pick_changed_by_removal=p_fs_chg, share_FM_pick_changed_by_removal=p_fm_chg)
    L.append(f'\n**H19d (DESCRIPTIVE, scoring stage only; not in the Holm family)**: flagged = a scoring cell with an unstable MuJoCo warning, a clock reset or a non-finite value. Analytic argument (written before the run): a diverged scoring rollout is recorded as the clipped worst value 1.0, which can only make a candidate be REJECTED by argmin / hit06, never selected, so unstable scoring cannot create the multi-model gain; in the CAL smoke every flagged cell was also raw >= 1 and the centre columns of FS, FM, LS, LM and FMs had none (R1 and FSrst4 had a few). Search-stage (CMA-ES) warnings are not covered.')
    L.append(f'  Candidates with a flagged cell in the centre or any FM member are removed from the pools of BOTH FS and FM8 (symmetric). G_raw {fmt(ci_Graw)}; G_clean {fmt(ci_Gcl)}; D = G_clean - 0.5 G_raw {fmt(ci_Dret)} -> {d_lab}. G_raw - G_clean (paired, how much is lost) {fmt(bt.ci(G_raw - G_cl))}. Clip-flag (raw >= 1 m) removal: {fmt(ci_Gclip)}. Direct evidence: share of episodes in which the FS pick has a flag in an FM member {100*p_fs_flag:.2f}%; the FM8 pick is flagged {100*p_fm_flag:.2f}%; removal changes the FS pick in {100*p_fs_chg:.2f}% and the FM8 pick in {100*p_fm_chg:.2f}% of episodes.')
    L.append('\n| hypothesis | raw p | Holm p | verdict |\n|---|---|---|---|')
    for k in ('H19a', 'H19b', 'H19c', 'H19e', 'H19f', 'H19h'): L.append(f'| {k} | {pv[k]:.4f} | {adj[k]:.4f} | {V[k]}{"" if confirm else " [DESCRIPTIVE: N or exclusions]"} |')
    row, text = explain(V['H19a'] == 'SUPPORTED', spec_ok, V['H19c'], V['H19h'] == 'SUPPORTED', d_lab, g3_half); J['verdicts'] = V; J['explanation_row'] = dict(row=row, text=text, confirmatory=bool(confirm))
    L.append(f'\n{DESC}**Pre-written explanation row {row}**: {text}')
    # ================================================================ 4. descriptive: dt asymmetry, planner seed, instability prevalence, CPU
    L.append('\n## 4. Descriptive (not in the Holm family)\n')
    dt = dict(FS_minus_FSold=bt.ci(X['FS'] - X['FSold']), FM_minus_FSold=bt.ci(X['FM'] - X['FSold']), FM_minus_FS=bt.ci(X['FM'] - X['FS']), LS_minus_FSold=bt.ci(X['LS'] - X['FSold']), LS_minus_FS=bt.ci(X['LS'] - X['FS']))
    J['dt_asymmetry'] = dt; L.append('**dt asymmetry (retuned dt/4 R0 against the dt/2-tuned R0 on the same episodes)**: ' + '; '.join(f'{k} {fmt(v)}' for k, v in dt.items()) + f'. Disagreement FS vs FSold: {100*np.mean(X["FS"] != X["FSold"]):.1f}% of episodes.')
    ps = {}
    for nm, a0, a1 in (('FS', 'FS', 'FSps2'), ('LS', 'LS', 'LSps2')):
        d = X[a1] - X[a0]; ps[nm] = dict(rate_orig=bt.ci(X[a0]), rate_ps2=bt.ci(X[a1]), diff=bt.ci(d), flip_share=float(np.mean(X[a0] != X[a1])), sd_diff=float(d.std(ddof=1)) if n > 1 else float('nan'),
                                         sd_of_one_run=float(d.std(ddof=1) / np.sqrt(2)) if n > 1 else float('nan'), halfwidth_planner_only_pp=float(196 * d.std(ddof=1) / np.sqrt(2) / np.sqrt(n)) if n > 1 else float('nan'))
        L.append(f'**planner-seed noise, {nm}** (same episode, another CMA seed; descriptive): {nm} {lvl(ps[nm]["rate_orig"])}, other seed {lvl(ps[nm]["rate_ps2"])}; diff {fmt(ps[nm]["diff"])} pp; outcome flips in {100*ps[nm]["flip_share"]:.1f}% of episodes; SD of the paired difference {ps[nm]["sd_diff"]:.3f}; planner-seed-only 95% half-width of a {n}-episode rate {ps[nm]["halfwidth_planner_only_pp"]:.1f} pp (inference: sd(diff)/sqrt(2) per episode)')
    J['planner_seed'] = ps
    # instability prevalence
    prev = {}
    for nm in ('FS', 'FM', 'FM.k2', 'FMs', 'LS', 'LM', 'R1', 'R1i1.k2'):
        cells = [(np.asarray(r['conds'][nm]['W']) > 0) | np.asarray(r['conds'][nm]['R'], bool) | np.asarray(r['conds'][nm]['NF'], bool) for r in recs]; clip = [np.asarray(r['conds'][nm]['Sraw'], float) >= 1.0 for r in recs]
        prev[nm] = dict(cells_flagged=float(np.mean(np.concatenate([c.ravel() for c in cells]))), cells_clip=float(np.mean(np.concatenate([c.ravel() for c in clip]))), episodes_with_flag=float(np.mean([c.any() for c in cells])),
                        centre_flagged=float(np.mean(np.concatenate([c[:, 0] for c in cells]))), member_flagged=float(np.mean(np.concatenate([c[:, 1:].ravel() for c in cells]))) if cells[0].shape[1] > 1 else float('nan'))
    pb = np.concatenate([np.concatenate(list(r['proxy_bad'].values())) for r in recs]); prev['proxy_stage1_candidates_bad'] = float(pb.mean()); prev['true_plant_executions_inst'] = float(np.mean(np.concatenate([r['inst'] for r in recs]) > 0)); J['instability_prevalence'] = prev
    L.append('\n**Instability records** (share of scoring cells; "flag" = warning / clock reset / non-finite; "clip" = raw score >= 1 m): ' + '; '.join(f'{k}: flag {100*v["cells_flagged"]:.2f}% (centre {100*v["centre_flagged"]:.2f}%, members {100*v["member_flagged"]:.2f}%), clip {100*v["cells_clip"]:.2f}%, episodes with a flag {100*v["episodes_with_flag"]:.0f}%' for k, v in prev.items() if isinstance(v, dict)) + f'; proxy (stage-1 simulator) candidates with a reset {100*prev["proxy_stage1_candidates_bad"]:.2f}%; true-plant executions with INST>0 {100*prev["true_plant_executions_inst"]:.2f}%')
    # aggregator sensitivity (FM) and candidate-level facts
    L.append('\n**Aggregator sensitivity of FM (gain over FS, pp; c8 / c11)**: ' + '; '.join(f'{ag}: {fmt(bt.ci(P(lambda r: succ(r, pick(r, "FM", "c8", ag))) - X["FS"]))} / {fmt(bt.ci(P(lambda r: succ(r, pick(r, "FM", "c11", ag))) - X["FS"]))}' for ag in ('mean', 'cmean', 'hit04', 'hit06', 'max')))
    def dup(r, nm, tol=0.05):
        pool = list(r['conds'][nm]['pool']); n8 = r['conds'][nm]['n8']; C = np.asarray(r['cands']); ex = len(pool) - len(set(pool)); near = sum(any(np.abs(C[i] - C[j]).max() < tol for j in set(pool[:n8])) for i in pool[n8:])
        return len(set(pool)), ex, near
    dd = np.array([dup(r, 'FM') for r in recs], float); dx = np.array([dup(r, 'FSx4') for r in recs], float)
    J['candidate_counts'] = dict(FM_unique_mean=float(dd[:, 0].mean()), FM_share_episodes_exact_duplicate=float((dd[:, 1] > 0).mean()), FM_own_candidates_within_0p05rad_of_a_c8_candidate_mean=float(dd[:, 2].mean()), FSx4_unique_mean=float(dx[:, 0].mean()), FSx4_share_episodes_exact_duplicate=float((dx[:, 1] > 0).mean()))
    L.append(f'\n**Effective candidates**: FM pool (11 nominal): {dd[:, 0].mean():.2f} unique, exact duplicates in {100*(dd[:, 1] > 0).mean():.1f}% of episodes, {dd[:, 2].mean():.2f} of the 3 member-own candidates within 0.05 rad (max-abs over the 4x3 knots) of a c8 candidate; FSx4 pool: {dx[:, 0].mean():.2f} unique, duplicates in {100*(dx[:, 1] > 0).mean():.1f}% of episodes.')
    cp = {k: float(np.mean([r['cpu'][k] for r in recs])) for k in ('total', 'fs_old', 'fit', 'nets', 'stage1_centres', 'plan_score_total', 'exec')}; J['cpu_mean_s'] = cp; ne = {k: float(np.mean([r['neval'].get(k, np.nan) for r in recs])) for k in recs[0]['neval']}; J['mean_cmaes_rollouts'] = ne
    L.append('\n**CPU (s per episode, mean)**: ' + ', '.join(f'{k} {v:.1f}' for k, v in cp.items()) + f'. CMA-ES rollouts actually run (0 = cache hit): ' + ', '.join(f'{k} {v:.0f}' for k, v in ne.items()))
    json.dump(J, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); open(os.path.join(out, 'table.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('\nwritten to', out)
if __name__ == '__main__': main()
