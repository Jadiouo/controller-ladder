"""spike20 offline analysis (pure numpy on the per-episode pickles <ep dir>/<tag>_<seed>.pkl). Implements sections 3 and 4 of the pre-specified rule card v12 (not part of this repository; only its sha256 is published, results/spike20/lock.json).
WRITTEN BEFORE ANY RESULT OF THE FRESH SEEDS EXISTS.
usage:
  analyze20.py formal [--final] [--block 32]     formal decision on the seeds 711000-712999 (ep_formal/formal_*.pkl). Needs the lock (lock20.verify). REFUSES unless every one of the 2000 seeds is decided (a pickle or an .err.json exists) -- no peeking mid-run;
                                                 --final: the run stopped at the CPU cap: the decided seeds must be a gap-free prefix of whole blocks with >= 1600 valid episodes (the stop is by CPU, never by results). Writes results/spike20/summary.json and table.md; never overwrites.
  analyze20.py sd <tag> [--dir ep_final]         SD-ONLY mode (pilot on seen seeds): per-episode SDs (pp) of the five tests' quantities, unstable share, CPU, errors. Never prints a mean, a point estimate or a direction of any contrast.
  analyze20.py power <sd.json>                   power table for n = 1200 / 1600 / 2000 from SDs (card section 2, five-test correction)
  analyze20.py --selftest                        synthetic data through every decision branch (grid + end-to-end scenarios), exclusivity / exhaustiveness, refusal on incomplete data, rule extraction against an independent implementation
Conventions: S = min tip distance (m) in the closed-loop model, clipped at 1.0, LOWER = BETTER. Outcome of a rule = plant success (0/1) of the candidate it selects ('cen' = argmin of the first column; 'hit06' / 'hit08' = argmin[-(share of the columns with S < 0.06 / 0.08) + 1e-3 mean S], first index on ties; 'mean' = argmin mean S; 'max' = argmin[max S + 1e-3 mean S]).
Quantities (per episode; pp = 100 x mean): gain_c(pool) = outcome(c) - outcome(S) of the same pool and mode; Mbar = mean over the pools of gain_M; cbar likewise; D_c = cbar - Mbar / 2 for c in {NP (= N+), X, P}; Q2 = H3 - H1 (F pool, absolute width b);  E = outcome(M, F pool) - outcome(S, L pool).
Intervals: paired percentile bootstrap, 20000 resamples, ONE shared resample index (rng 20) for every quantity. G: 95 % two-sided (p2.5 > 0). Q1 / Q2 / Q3: 99 % two-sided (Bonferroni over the five tests); Q3 'difference < 5' uses the 98 % interval (p1, p99) wholly inside (-5, +5)."""
import sys, os, json, pickle, glob, argparse, itertools, tempfile, shutil, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..')); sys.path.insert(0, os.path.join(ROOT, 'spike19')); sys.path.insert(0, H)
import analyze19 as AN
S20 = os.path.join(ROOT, '.scratch/s20'); RES20 = os.path.join(ROOT, 'results/spike20')
FORMAL_SEEDS = list(range(711000, 713000)); N_PLANNED = 2000; N_MIN_VALID = 1600; MAX_EXCL_FRAC = 0.05; B_BOOT = 20000; BOOT_RNG = 20; G_MIN_EST = 3.0      # the gate also needs a point estimate of at least 3 pp (card section 3)
POOLS = ('F', 'L'); MODES = ('fine', 'fcr', 'coarse'); SRC = ('NP', 'X', 'P'); SENS = ('coarse', 'hit08', 'mean', 'fcr')        # SENS: coarse = mode coarse (hit06); hit08 / mean = fine mode with another aggregator; fcr = fine rollout with coarse replay (reported, not part of the decision)
# ------------------------------------------------------------------------------------------------ rule extraction
def pick_succ(rec, name, agg, cols=None, pool='all'):
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0); ids = np.asarray(c['pool'])
    if pool == 'c8': S, ids = S[:c['n8']], ids[:c['n8']]
    if cols is not None: S = S[:, cols]
    j, _ = AN.argsel(S, agg); return float(rec['succ'][int(ids[j])])
def episode_vectors(rec, strict=True):
    """dict key -> plant success (0/1; mean of several equivalent picks for H1 / H3) of one episode. Keys: '<pool>.S|<mode>', '<pool>.<rule>|<mode>|<agg>' (rule M NP X P; agg hit06 hit08 mean), fine extras '<pool>.N|fine|hit06', '<pool>.Xi|fine|hit06', 'L.M|fine|max', 'F.M|fine|max',
    'F.H1', 'F.H3', true-parameter centre 'T.S|fine' ..., original methods 'FS' 'FM8' 'FM' 'LS' 'LM8' 'LM' 'FSx4' 'LSx4'."""
    C = rec['conds']; o = {}; has = lambda nm: nm in C
    for p in POOLS:
        for m in MODES:
            o[f'{p}.S|{m}'] = pick_succ(rec, f'{p}.S|{m}', 'cen')
            for r in ('M',) + SRC:
                for agg in ('hit06', 'hit08', 'mean'):
                    if m != 'fine' and agg != 'hit06': continue
                    o[f'{p}.{r}|{m}|{agg}'] = pick_succ(rec, f'{p}.{r}|{m}', agg)
        for r in ('N', 'Xi'): o[f'{p}.{r}|fine|hit06'] = pick_succ(rec, f'{p}.{r}|fine', 'hit06')
        o[f'{p}.M|fine|max'] = pick_succ(rec, f'{p}.M|fine', 'max')
    o['F.H1'] = float(np.mean([pick_succ(rec, 'F.H|fine', 'cen', cols=[k]) for k in range(9)])); o['F.H3'] = float(np.mean([pick_succ(rec, 'F.H|fine', 'hit06', cols=list(range(3 * g, 3 * g + 3))) for g in range(3)]))
    if has('T.S|fine'):
        o['T.S|fine'] = pick_succ(rec, 'T.S|fine', 'cen'); o['T.S|coarse'] = pick_succ(rec, 'T.S|coarse', 'cen')
        for r in ('NP', 'Xi', 'M'): o[f'T.{r}|fine|hit06'] = pick_succ(rec, f'T.{r}|fine', 'hit06')
        if has('T.Ts|fine'): o['T.Ts|fine'] = pick_succ(rec, 'T.Ts|fine', 'cen')
    if has('FS'):
        o['FS'] = pick_succ(rec, 'FS', 'cen', pool='c8'); o['LS'] = pick_succ(rec, 'LS', 'cen', pool='c8'); o['FSx4'] = pick_succ(rec, 'FSx4', 'cen'); o['LSx4'] = pick_succ(rec, 'LSx4', 'cen')
        if has('FM'): o['FM8'] = pick_succ(rec, 'FM', 'hit06', pool='c8'); o['FM'] = pick_succ(rec, 'FM', 'hit06'); o['LM8'] = pick_succ(rec, 'LM', 'max', pool='c8'); o['LM'] = pick_succ(rec, 'LM', 'max')
    return o
def stack(recs):
    rows = [episode_vectors(r) for r in recs]; keys = sorted(set.intersection(*[set(r) for r in rows])); return {k: np.array([r[k] for r in rows], float) for k in keys}
# ------------------------------------------------------------------------------------------------ bootstrap
class Boot:
    def __init__(self, n, B=B_BOOT, rng=BOOT_RNG): self.n, self.B = n, B; self.idx = np.random.default_rng(rng).integers(0, n, (B, n), dtype=np.int32)
    def means(self, x):
        x = np.asarray(x, float); out = np.empty(self.B)
        for c in range(0, self.B, 2000): out[c:c + 2000] = x[self.idx[c:c + 2000]].mean(1)
        return out
    def stat(self, x):
        """est, per-episode SD and percentiles of the bootstrap means, all in pp"""
        x = np.asarray(x, float); b = self.means(x) * 100; P = np.percentile(b, [0.5, 1, 2.5, 97.5, 99, 99.5])
        return dict(est=float(x.mean() * 100), sd=float(x.std(ddof=1) * 100), p005=float(P[0]), p01=float(P[1]), p025=float(P[2]), p975=float(P[3]), p99=float(P[4]), p995=float(P[5]))
# ------------------------------------------------------------------------------------------------ the quantities
def gain(O, p, r, mode='fine', agg='hit06'): return O[f'{p}.{r}|{mode}|{agg}'] - O[f'{p}.S|{mode}']
def quantities(O, mode='fine', agg='hit06'):
    """dict name -> per-episode vector for one (mode, aggregator)"""
    q = {}; q['Mbar'] = 0.5 * (gain(O, 'F', 'M', mode, agg) + gain(O, 'L', 'M', mode, agg))
    for p in POOLS: q[f'gain_M.{p}'] = gain(O, p, 'M', mode, agg)
    for c in SRC:
        q[f'cbar.{c}'] = 0.5 * (gain(O, 'F', c, mode, agg) + gain(O, 'L', c, mode, agg)); q[f'D.{c}'] = q[f'cbar.{c}'] - 0.5 * q['Mbar']
        for p in POOLS: q[f'gain_{c}.{p}'] = gain(O, p, c, mode, agg)
    q['E'] = O[f'F.M|{mode}|{agg}'] - O[f'L.S|{mode}']
    return q
def primary_vectors(O):
    """the five tests' quantities (fine, hit06) + the sensitivity versions used by the decision"""
    q = quantities(O); v = dict(G=q['Mbar'], Q2=O['F.H3'] - O['F.H1'], E=q['E']); v.update({f'D.{c}': q[f'D.{c}'] for c in SRC})
    for s, (mode, agg) in dict(coarse=('coarse', 'hit06'), hit08=('fine', 'hit08'), mean=('fine', 'mean'), fcr=('fcr', 'hit06')).items():
        qs = quantities(O, mode, agg); v[f'E@{s}'] = qs['E']; v[f'Mbar@{s}'] = qs['Mbar']
        for c in SRC: v[f'D.{c}@{s}'] = qs[f'D.{c}']
    return v
# ------------------------------------------------------------------------------------------------ decision logic (card sections 3 and 4); pure function of the statistics
def decide(st, data):
    """st: dict of Stat dicts for keys G, Q2, E, D.<c> and the sensitivity point estimates E@<s>, D.<c>@<s> (key -> Stat or {'est': x}); data: dict(n_valid, n_excluded, n_planned, complete).
    Returns a flat dict of labels. The labels of every test are mutually exclusive by construction (lower <= upper); Q3 'larger' and 'equal' may both hold (card)."""
    out = {}
    out['data_ok'] = bool(data['complete'] and data['n_valid'] >= N_MIN_VALID and data['n_excluded'] <= MAX_EXCL_FRAC * data['n_planned'])
    G = st['G']; out['G_pass'] = bool(G['p025'] > 0 and G['est'] >= G_MIN_EST)
    for c in SRC:
        D = st[f'D.{c}']; out[f'Q1.{c}'] = 'ge_half' if D['p005'] > 0 else ('lt_half' if D['p995'] < 0 else 'undecidable')
    Q2 = st['Q2']; out['Q2'] = 'holds' if Q2['p005'] > 3 else ('not_hold' if Q2['p995'] < 3 else 'undecidable')
    E = st['E']; out['Q3_larger'] = ('scoring' if E['est'] > 0 else 'estimator') if (E['p005'] > 0 or E['p995'] < 0) else 'none'; out['Q3_equal_within_5'] = bool(E['p01'] > -5 and E['p99'] < 5)
    out['Q3'] = 'larger_' + out['Q3_larger'] if out['Q3_larger'] != 'none' else ('equal_within_5' if out['Q3_equal_within_5'] else 'undecidable'); out['Q3_both_sentences'] = bool(out['Q3_larger'] != 'none' and out['Q3_equal_within_5'])
    sens_ok = {c: all(st[f'D.{c}@{s}']['est'] > 0 for s in ('coarse', 'hit08', 'mean')) for c in SRC}; out['a_sources'] = [c for c in SRC if out[f'Q1.{c}'] == 'ge_half' and sens_ok[c]]
    ec, ef = st['E@coarse']['est'], E['est']; out['b'] = bool(out['Q3_larger'] != 'none' and ec != 0 and np.sign(ec) == np.sign(ef)); out['a'] = bool(out['a_sources'])
    if not out['data_ok']: out['decision'] = 'shelve_data_insufficient'
    elif not out['G_pass']: out['decision'] = 'shelve_gate_failed'
    elif out['a'] or out['b']: out['decision'] = 'continue'
    else: out['decision'] = 'shelve_no_main_finding'
    out['basis'] = (['a:' + c for c in out['a_sources']] if out['a'] else []) + (['b'] if out['b'] else []) if out['decision'] == 'continue' else []
    out['reported_not_main'] = [x for x in (('Q1_none_ge_half' if not any(out[f'Q1.{c}'] == 'ge_half' for c in SRC) else None), ('Q3_equal_within_5' if out['Q3_equal_within_5'] else None), ('Q2_holds' if out['Q2'] == 'holds' else None)) if x]
    return out
DECISIONS = ('continue', 'shelve_gate_failed', 'shelve_no_main_finding', 'shelve_data_insufficient')
# ------------------------------------------------------------------------------------------------ data loading (no peeking: refuses on incomplete data)
def load_dir(tag, dirname):
    d = os.path.join(S20, dirname); pk = {int(os.path.basename(f).split('_')[-1][:-4]): f for f in glob.glob(os.path.join(d, f'{tag}_*.pkl'))}; er = {int(os.path.basename(f).split('_')[-1].split('.')[0]): f for f in glob.glob(os.path.join(d, f'{tag}_*.err.json'))}
    return pk, er
def load_formal(tag='formal', dirname='ep_formal', seeds=FORMAL_SEEDS, final=False, block=32):
    """returns (records, excluded seeds, complete flag); raises SystemExit unless the data are complete (or, with final, a gap-free prefix of whole blocks with >= N_MIN_VALID valid episodes)"""
    pk, er = load_dir(tag, dirname); decided = [s for s in seeds if s in pk or s in er]; undecided = [s for s in seeds if s not in pk and s not in er]
    if not undecided: use = list(seeds)
    elif final:
        npre = 0
        while npre < len(seeds) and seeds[npre] in pk or (npre < len(seeds) and seeds[npre] in er): npre += 1
        if len(decided) != npre: raise SystemExit(f'refuse (--final): the decided seeds are not a gap-free prefix ({len(decided)} decided, prefix {npre})')
        use = seeds[:(npre // block) * block]
        if sum(s in pk for s in use) < N_MIN_VALID: raise SystemExit(f'refuse (--final): fewer than {N_MIN_VALID} valid episodes in the prefix of whole blocks ({sum(s in pk for s in use)})')
    else: raise SystemExit(f'refuse: {len(undecided)} of {len(seeds)} seeds are not decided yet (no pickle, no .err.json): no analysis before the run is complete (no peeking)')
    recs = [pickle.load(open(pk[s], 'rb')) for s in use if s in pk]; excl = [s for s in use if s in er and s not in pk]; return recs, excl, use
# ------------------------------------------------------------------------------------------------ statistics -> summary
def descriptive(O, boot):
    """everything that is reported but is not a test: levels, per-pool gains, N / X_iso, L-pool max, interaction, true-parameter centre, original methods"""
    d = {}; lv = lambda k: boot.stat(O[k]); lvl = {k: dict(est=float(O[k].mean() * 100), sd=float(O[k].std(ddof=1) * 100)) for k in O}; d['levels_pp'] = lvl
    for m in MODES:
        q = quantities(O, m)
        for k in ('Mbar', 'gain_M.F', 'gain_M.L') + tuple(f'cbar.{c}' for c in SRC) + tuple(f'gain_{c}.{p}' for c in SRC for p in POOLS): d[f'{k}@{m}'] = boot.stat(q[k])
    for p in POOLS:
        d[f'gain_N.{p}'] = boot.stat(O[f'{p}.N|fine|hit06'] - O[f'{p}.S|fine']); d[f'gain_Xi.{p}'] = boot.stat(O[f'{p}.Xi|fine|hit06'] - O[f'{p}.S|fine'])
    d['Nbar'] = boot.stat(0.5 * sum(O[f'{p}.N|fine|hit06'] - O[f'{p}.S|fine'] for p in POOLS)); d['Xibar'] = boot.stat(0.5 * sum(O[f'{p}.Xi|fine|hit06'] - O[f'{p}.S|fine'] for p in POOLS))
    d['L_pool_max_gain'] = boot.stat(O['L.M|fine|max'] - O['L.S|fine']); d['F_pool_max_gain'] = boot.stat(O['F.M|fine|max'] - O['F.S|fine'])
    d['interaction_(M_F-S_F)-(M_L-S_L)'] = boot.stat((O['F.M|fine|hit06'] - O['F.S|fine']) - (O['L.M|fine|hit06'] - O['L.S|fine'])); d['H3'] = lv('F.H3'); d['H1'] = lv('F.H1')
    if 'T.S|fine' in O:
        for r in ('NP', 'Xi', 'M'): d[f'T.{r}-T.S'] = boot.stat(O[f'T.{r}|fine|hit06'] - O['T.S|fine'])
        if 'T.Ts|fine' in O: d['T.Ts-T.S'] = boot.stat(O['T.Ts|fine'] - O['T.S|fine'])
    if 'FS' in O:
        d['FM8-FS'] = boot.stat(O['FM8'] - O['FS']) if 'FM8' in O else None; d['FM-LS (old link)'] = boot.stat(O['FM'] - O['LS']) if 'FM' in O else None
    return d
def flag_shares(recs):
    """share of scoring cells flagged unstable (MuJoCo unstable warning, clock reset or non-finite) per condition family and mode"""
    acc = {}
    for r in recs:
        for nm, c in r['conds'].items():
            F = ((np.asarray(c['W']) > 0) | np.asarray(c['R'], bool) | np.asarray(c['NF'], bool)); fam = ('orig' if '|' not in nm else nm.split('.')[0] + '.' + nm.split('|')[1]); a = acc.setdefault(fam, [0, 0]); a[0] += int(F.sum()); a[1] += F.size
    return {k: dict(flagged=v[0], cells=v[1], share=v[0] / v[1] if v[1] else float('nan')) for k, v in sorted(acc.items())}
def cpu_stats(recs, excl_cpu=()):
    t = np.array([r['cpu']['total'] for r in recs]); e = np.array([r['cpu']['exec'] for r in recs]); return dict(n=len(t), mean_s=float(t.mean()), sd_s=float(t.std(ddof=1)), min_s=float(t.min()), max_s=float(t.max()), exec_mean_s=float(e.mean()), total_h=float((t.sum() + sum(excl_cpu)) / 3600))
# ------------------------------------------------------------------------------------------------ formal analysis
def fmt(s, d=1): return f"{s['est']:+.{d}f} [{s['p005']:+.{d}f}, {s['p995']:+.{d}f}]"
def run_formal(final=False, block=32, out_dir=RES20, check_lock=True):
    if check_lock:
        import lock20; e = lock20.verify()
        if e: raise SystemExit('refuse: lock check failed:\n' + '\n'.join(e))
    recs, excl, used = load_formal(final=final, block=block); n = len(recs); data = dict(n_planned=len(used), n_valid=n, n_excluded=len(excl), complete=True, excluded_seeds=excl, n_full_plan=N_PLANNED)
    if not final and len(used) != N_PLANNED: raise SystemExit('refuse: internal: planned seeds mismatch')
    O = stack(recs); boot = Boot(n); v = primary_vectors(O); st = {k: boot.stat(x) for k, x in v.items()}; dec = decide(st, data); desc = descriptive(O, boot); summ = dict(data=data, decision=dec, stats=st, descriptive=desc, flags=flag_shares(recs), cpu=cpu_stats(recs), seeds=[recs[0]['seed'], recs[-1]['seed']])
    fs, ft = os.path.join(out_dir, 'summary.json'), os.path.join(out_dir, 'table.md')
    if os.path.exists(fs) or os.path.exists(ft): raise SystemExit(f'refuse: {fs} / {ft} exist (a result is never overwritten)')
    os.makedirs(out_dir, exist_ok=True); json.dump(summ, open(fs, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); open(ft, 'w').write(table_md(summ)); print(json.dumps(dec, indent=1)); return summ
def table_md(s):
    d, st, de, dc = s['data'], s['stats'], s['descriptive'], s['decision']; L = []; P = L.append
    P(f"# spike20 formal result (seeds {s['seeds'][0]}..{s['seeds'][1]}; n_valid {d['n_valid']}, excluded {d['n_excluded']}, planned {d['n_planned']})\n"); P(f"**Decision: {dc['decision']}**  basis: {dc['basis']}  data_ok: {dc['data_ok']}  G_pass: {dc['G_pass']}\n")
    P('## Tests (fine mode, hit06; pp; 99 % CI except G 95 %)\n'); P('| quantity | estimate [interval] | SD | label |'); P('|---|---|---|---|')
    G = st['G']; P(f"| G  Mbar (M - S, mean of the pools), 95 % | {G['est']:+.1f} [{G['p025']:+.1f}, {G['p975']:+.1f}] | {G['sd']:.1f} | {'pass' if dc['G_pass'] else 'fail'} |")
    for c in SRC: D = st[f'D.{c}']; P(f"| Q1  D_{c} = {c}bar - Mbar/2 | {fmt(D)} | {D['sd']:.1f} | {dc[f'Q1.{c}']} |")
    Q2 = st['Q2']; P(f"| Q2  H3 - H1 (vs 3) | {fmt(Q2)} | {Q2['sd']:.1f} | {dc['Q2']} |"); E = st['E']; P(f"| Q3  E = M(F) - S(L) | {fmt(E)} (98 %: [{E['p01']:+.1f}, {E['p99']:+.1f}]) | {E['sd']:.1f} | {dc['Q3']}{' (both sentences)' if dc['Q3_both_sentences'] else ''} |")
    P('\n## Sensitivities (point estimates; the decision uses coarse / hit08 / mean)\n'); P('| quantity | fine hit06 | coarse | hit08 | mean | fine+coarse replay |'); P('|---|---|---|---|---|---|')
    for c in SRC: P(f"| D_{c} | {st[f'D.{c}']['est']:+.1f} | " + ' | '.join(f"{st[f'D.{c}@{x}']['est']:+.1f}" for x in SENS) + ' |')
    P(f"| E | {E['est']:+.1f} | " + ' | '.join(f"{st[f'E@{x}']['est']:+.1f}" for x in SENS) + ' |'); P(f"| Mbar | {G['est']:+.1f} | " + ' | '.join(f"{st[f'Mbar@{x}']['est']:+.1f}" for x in SENS) + ' |')
    P('\n## Per pool (fine, hit06; pp, 99 % CI)\n'); P('| quantity | F pool | L pool |'); P('|---|---|---|'); P(f"| M - S | {fmt(de['gain_M.F@fine'])} | {fmt(de['gain_M.L@fine'])} |")
    for c in SRC: P(f"| {c} - S | {fmt(de[f'gain_{c}.F@fine'])} | {fmt(de[f'gain_{c}.L@fine'])} |")
    for r in ('N', 'Xi'): P(f"| {r} - S (descriptive) | {fmt(de[f'gain_{r}.F'])} | {fmt(de[f'gain_{r}.L'])} |")
    P(f"\nInteraction (M_F - S_F) - (M_L - S_L), descriptive: {fmt(de['interaction_(M_F-S_F)-(M_L-S_L)'])}. Reported but not a main finding: {dc['reported_not_main']}.\n"); P('## Execution\n'); P(f"CPU: {json.dumps(s['cpu'])}\n"); P('Unstable scoring cells: ' + json.dumps({k: round(v['share'], 4) for k, v in s['flags'].items()}))
    return '\n'.join(L) + '\n'
# ------------------------------------------------------------------------------------------------ SD-only mode (pilot)
def sd_report(tag, dirname):
    pk, er = load_dir(tag, dirname); recs = [pickle.load(open(pk[s], 'rb')) for s in sorted(pk)]; n = len(recs); O = stack(recs); v = primary_vectors(O); sd = lambda x: float(np.asarray(x).std(ddof=1) * 100)
    out = dict(n_valid=n, n_error_seeds=len(er), seeds=[recs[0]['seed'], recs[-1]['seed']])
    out['sd_pp'] = {'G (Mbar, fine hit06)': sd(v['G']), 'Q1 D_NP': sd(v['D.NP']), 'Q1 D_X': sd(v['D.X']), 'Q1 D_P': sd(v['D.P']), 'Q2 H3-H1': sd(v['Q2']), 'Q3 E': sd(v['E'])}
    for m in MODES:
        q = quantities(O, m); out['sd_pp'][f'Mbar@{m}'] = sd(q['Mbar']); out['sd_pp'][f'E@{m}'] = sd(q['E'])
        for c in SRC: out['sd_pp'][f'D_{c}@{m}'] = sd(q[f'D.{c}'])
    for p in POOLS:
        for r in ('M',) + SRC + ('N', 'Xi'):
            k = f'{p}.{r}|fine|hit06'; out['sd_pp'][f'gain_{r}.{p}@fine'] = sd(O[k] - O[f'{p}.S|fine'])
    out['sd_pp']['H1'] = sd(O['F.H1']); out['sd_pp']['H3'] = sd(O['F.H3'])
    out['unstable_share'] = {k: round(x['share'], 4) for k, x in flag_shares(recs).items()}; out['cpu'] = cpu_stats(recs); return out
def power_table(sd, ns=(1200, 1600, 2000)):
    """normal approximation (as card section 2): true effects on the 'wrong' side of the line by the given margins; z values: G 1.96 (95 %), Q1 / Q2 / Q3 'different' 2.576 (99 %), Q3 'equal' 2.326 (98 % interval inside +-5)"""
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2))); z95, z99, z98 = 1.959964, 2.575829, 2.326348; out = {}
    for n in ns:
        r = {}; se = lambda s: s / sqrt(n)
        r['G: true gain 5'] = Phi(5 / se(sd['G']) - z95)
        for c in SRC: r[f'Q1 {c}: 2.5 from half'] = Phi(2.5 / se(sd[f'D_{c}']) - z99)
        r['Q2: 2.5 above 3'] = Phi(2.5 / se(sd['Q2']) - z99); s = se(sd['E']); eq = lambda t: max(0.0, Phi((5 - z98 * s - t) / s) - Phi((-5 + z98 * s - t) / s)); df = lambda t: Phi(t / s - z99) + Phi(-t / s - z99)
        r['Q3: true diff 0 -> equal'] = eq(0.0); r['Q3: true diff 2.5 -> equal'] = eq(2.5); r['Q3: true diff 2.5 -> different'] = df(2.5); r['Q3: true diff 5 -> different'] = df(5.0); r['Q3: true diff 5 -> equal'] = eq(5.0); out[n] = r
    return out
# ------------------------------------------------------------------------------------------------ selftest
def _indep_pick(S, agg):
    """independent re-implementation of the selection rules with explicit loops (first index on ties)"""
    best, bj = None, 0
    for j in range(S.shape[0]):
        row = [min(float(x), 1.0) for x in S[j]]; mean = sum(row) / len(row)
        if agg == 'cen': key = row[0]
        elif agg == 'mean': key = mean
        elif agg == 'max': key = max(row) + 1e-3 * mean
        else: thr = float(agg[3:]) / 100; key = -(sum(1 for x in row if x < thr) / len(row)) + 1e-3 * mean
        if best is None or key < best: best, bj = key, j
    return bj
def _fake_rec(rng, seed):
    """a record with every condition the analysis reads, random scores / outcomes"""
    ids = {'F': list(range(0, 11)), 'L': list(range(11, 22)), 'T': list(range(22, 30))}; succ = (rng.random(30) < 0.6).astype(float); C = {}
    def add(nm, pool, ncol, n8=None): C[nm] = dict(pool=ids[pool] if pool in ids else pool, n8=len(ids[pool]) if n8 is None else n8, S=rng.random((len(ids[pool]) if pool in ids else len(pool), ncol)) * 0.3, W=np.zeros((len(ids[pool]), ncol), int), R=np.zeros((len(ids[pool]), ncol), bool), NF=np.zeros((len(ids[pool]), ncol), bool))
    for p in POOLS:
        for m in MODES:
            for r, nc in (('S', 1), ('M', 4), ('NP', 4), ('X', 4), ('P', 4)): add(f'{p}.{r}|{m}', p, nc)
        for r in ('N', 'Xi'): add(f'{p}.{r}|fine', p, 4 if r == 'N' else 4)
    add('F.H|fine', 'F', 9)
    for nm, nc in (('T.S|coarse', 1), ('T.S|fine', 1), ('T.NP|fine', 4), ('T.Xi|fine', 4), ('T.M|fine', 4), ('T.Ts|fine', 1)): add(nm, 'T', nc)
    ids8 = {'FS': 'F', 'LS': 'L'}
    for nm, p, nc in (('FS', 'F', 1), ('LS', 'L', 1), ('FSx4', 'F', 1), ('LSx4', 'L', 1)): add(nm, p, nc, 8)
    C['FM'] = dict(pool=ids['F'][:8] + [30, 31, 32], n8=8, S=rng.random((11, 4)) * 0.3, W=np.zeros((11, 4), int), R=np.zeros((11, 4), bool), NF=np.zeros((11, 4), bool)); C['LM'] = dict(C['FM']); C['LM']['pool'] = ids['L'][:8] + [33, 34, 35]; C['LM']['S'] = rng.random((11, 4)) * 0.3
    succ = np.concatenate([succ, (rng.random(6) < 0.6).astype(float)]); cpu = dict(total=100.0 + rng.random(), exec=10.0)
    return dict(conds=C, succ=succ, seed=seed, cpu=cpu)
def _synth_O(n, rng, p, jitter=0.12):
    """per-episode outcome arrays with controlled success probabilities p[key] (shared latent per episode so that the paired differences have a realistic SD)"""
    u = rng.random(n); return {k: ((u + jitter * rng.standard_normal(n)) < pv).astype(float) for k, pv in p.items()}
def _scenario_probs(base=0.60, m_gain=0.08, src=None, l_s=None, coarse_flip=()):
    """success probabilities for every key the decision reads. src: dict c -> fraction of the M gain recovered (both pools); l_s: success probability of S in the L pool (default base)"""
    src = src or {}; ls = base if l_s is None else l_s; p = {}
    for mode in MODES:
        for pool in POOLS:
            s0 = base if pool == 'F' else ls; p[f'{pool}.S|{mode}'] = s0
            for agg in ('hit06', 'hit08', 'mean'):
                p[f'{pool}.M|{mode}|{agg}'] = s0 + m_gain
                for c in SRC: p[f'{pool}.{c}|{mode}|{agg}'] = s0 + m_gain * src.get(c, 0.0) * (-1 if (c in coarse_flip and (mode == 'coarse' or agg != 'hit06')) else 1)
    p['F.H1'] = base; p['F.H3'] = base + 0.06; return p
def selftest(n=2000, B=3000):
    ok = True; msgs = []
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); msgs.append(('PASS ' if cond else 'FAIL ') + name)
    # (1) rule extraction against the independent implementation on random records
    rng = np.random.default_rng(1); good = True
    for i in range(30):
        r = _fake_rec(rng, 711000 + i); o = episode_vectors(r)
        for p in POOLS:
            for m in MODES:
                for rule in ('M', 'NP', 'X', 'P'):
                    for agg in (('hit06', 'hit08', 'mean') if m == 'fine' else ('hit06',)):
                        c = r['conds'][f'{p}.{rule}|{m}']; j = _indep_pick(c['S'], agg); good &= o[f'{p}.{rule}|{m}|{agg}'] == r['succ'][c['pool'][j]]
                c = r['conds'][f'{p}.S|{m}']; good &= o[f'{p}.S|{m}'] == r['succ'][c['pool'][_indep_pick(c['S'], 'cen')]]
        c = r['conds']['F.H|fine']; h1 = np.mean([r['succ'][c['pool'][_indep_pick(c['S'][:, [k]], 'cen')]] for k in range(9)]); h3 = np.mean([r['succ'][c['pool'][_indep_pick(c['S'][:, 3 * g:3 * g + 3], 'hit06')]] for g in range(3)]); good &= abs(o['F.H1'] - h1) < 1e-12 and abs(o['F.H3'] - h3) < 1e-12
    chk('rule extraction (S, M, N+, X, P, H1, H3; hit06 / hit08 / mean; 3 modes) equals an independent implementation on 30 random records', good)
    # (2) decision grid: every combination of the discretised statistics -> one label, equal to an independent truth table
    def mk(est, lo, hi, p025=None, p975=None, p01=None, p99=None): return dict(est=est, p005=lo, p995=hi, p025=lo if p025 is None else p025, p975=hi if p975 is None else p975, p01=lo if p01 is None else p01, p99=hi if p99 is None else p99)
    Gs = {'pass': mk(5, 3, 7, 3, 7), 'fail': mk(1, -2, 4, -1, 3), 'small': mk(2, 0.6, 3.4, 1, 3)}; D = {'ge': mk(3, 1, 5), 'lt': mk(-3, -5, -1), 'un': mk(0.5, -2, 3)}; Q2s = {'holds': mk(8, 5, 11), 'not': mk(1, -2, 2.5), 'un': mk(4, 1, 7)}
    Es = {'pos': mk(8, 4, 12, p01=3, p99=13), 'neg': mk(-8, -12, -4, p01=-13, p99=-3), 'eq': mk(0.5, -3, 4, p01=-3.5, p99=4.5), 'both': mk(2, 0.5, 3.5, p01=0.2, p99=3.8), 'un': mk(1, -9, 11, p01=-8, p99=10)}
    signs = (1, -1); ngrid = 0; labs = set(); allgood = True
    for g, d1, d2, d3, q2, e, ec_s, sensflags, dat in itertools.product(Gs, D, D, D, Q2s, Es, (1, -1, 0), range(8), ((True, 2000, 0), (True, 1700, 80), (True, 1599, 10), (False, 1500, 0), (True, 1900, 101))):
        sens = {}
        for ci, c in enumerate(SRC):
            for si, s in enumerate(('coarse', 'hit08', 'mean')): sens[f'D.{c}@{s}'] = dict(est=(-1.0 if (sensflags >> ((si + ci) % 3)) & 1 else 1.0))
        st = dict(G=Gs[g], Q2=Q2s[q2], E=Es[e], **{'D.NP': D[d1], 'D.X': D[d2], 'D.P': D[d3]}, **sens); st['E@coarse'] = dict(est=ec_s * 2.0); st['E@fcr'] = dict(est=1.0)
        data = dict(complete=dat[0], n_valid=dat[1], n_excluded=dat[2], n_planned=2000)
        r = decide(st, data); ngrid += 1; labs.add(r['decision'])
        # independent truth table
        data_ok = dat[0] and dat[1] >= 1600 and dat[2] <= 100; gate = (Gs[g]['p025'] > 0 and Gs[g]['est'] >= 3.0)
        q1 = [('ge' if x['p005'] > 0 else 'lt' if x['p995'] < 0 else 'un') for x in (D[d1], D[d2], D[d3])]
        a = any(q1[i] == 'ge' and all(st[f'D.{c}@{s}']['est'] > 0 for s in ('coarse', 'hit08', 'mean')) for i, c in enumerate(SRC)); ex0 = (Es[e]['p005'] > 0 or Es[e]['p995'] < 0); b = ex0 and ec_s != 0 and (ec_s > 0) == (Es[e]['est'] > 0)
        exp = 'shelve_data_insufficient' if not data_ok else ('shelve_gate_failed' if not gate else ('continue' if (a or b) else 'shelve_no_main_finding'))
        allgood &= (r['decision'] == exp) and (r['decision'] in DECISIONS) and sum(r['decision'] == k for k in DECISIONS) == 1 and sum(r[f'Q1.{c}'] == x for c in SRC for x in ('ge_half',)) == q1.count('ge') and (r['Q2'] in ('holds', 'not_hold', 'undecidable'))
        allgood &= (r['Q3_both_sentences'] == (r['Q3_larger'] != 'none' and r['Q3_equal_within_5'])) and ((r['decision'] == 'continue') == bool(r['basis']))
    chk(f'decision grid: {ngrid} combinations, each gets exactly one of {len(DECISIONS)} decisions, equal to the independent truth table; labels seen: {sorted(labs)}', allgood and labs == set(DECISIONS))
    # (3) end-to-end scenarios (synthetic outcomes -> bootstrap -> decision)
    boot = Boot(n, B); data_full = dict(complete=True, n_valid=n, n_excluded=0, n_planned=2000)
    def run(p, seed=3, data=None, exp=None, name=''):
        rng = np.random.default_rng(seed); O = _synth_O(n, rng, p); st = {k: boot.stat(x) for k, x in primary_vectors(O).items()}; d = decide(st, data or data_full); chk(f'scenario {name}: decision {d["decision"]} (expected {exp}); basis {d["basis"]}; Q1 {[d["Q1." + c] for c in SRC]}; Q3 {d["Q3"]}; G_pass {d["G_pass"]}', d['decision'] == exp); return d
    d1 = run(_scenario_probs(m_gain=0.0), exp='shelve_gate_failed', name='no gain')
    d2 = run(_scenario_probs(m_gain=0.10, src=dict(NP=1.0, X=0.2, P=0.0), l_s=0.70), exp='continue', name='gain 10, N+ recovers all')
    d3 = run(_scenario_probs(m_gain=0.10, src=dict(X=1.0), l_s=0.70), exp='continue', name='gain 10, X recovers all')
    d4 = run(_scenario_probs(m_gain=0.10, src=dict(), l_s=0.45), exp='continue', name='gain 10, nothing recovered, big scoring-vs-estimator difference (b)')
    d5 = run(_scenario_probs(m_gain=0.10, src=dict(), l_s=0.70), exp='shelve_no_main_finding', name='gain 10, nothing recovered, equal credit')
    d6 = run(_scenario_probs(m_gain=0.10, src=dict(X=1.0), coarse_flip=('X',), l_s=0.70), exp='shelve_no_main_finding', name='X recovers all in fine, negative under the sensitivities (blocked)')
    d7 = run(_scenario_probs(m_gain=0.10, src=dict(NP=1.0), l_s=0.70), data=dict(complete=True, n_valid=1500, n_excluded=30, n_planned=2000), exp='shelve_data_insufficient', name='fewer than 1600 valid episodes')
    d8 = run(_scenario_probs(m_gain=0.10, src=dict(X=0.3, NP=0.0, P=0.0), l_s=0.75), exp='continue', name='gain 10, nothing recovered, estimator side larger (b, negative direction)')
    chk('scenario d8 Q3 direction = estimator', d8['Q3_larger'] == 'estimator'); chk('scenario d4 Q3 direction = scoring', d4['Q3_larger'] == 'scoring')
    chk('scenario d5 reports Q1_none_ge_half and Q3 equal', 'Q1_none_ge_half' in d5['reported_not_main'])
    # (4) refusal on incomplete data (temp dir, no peeking) and acceptance of complete / prefix data
    global S20
    tmp = tempfile.mkdtemp(prefix='sd20_', dir=S20)
    try:
        dd = os.path.join(tmp, 'epx'); os.makedirs(dd); seeds = list(range(711000, 711064)); rng = np.random.default_rng(5)
        for s in seeds[:40]: pickle.dump(_fake_rec(rng, s), open(os.path.join(dd, f'formal_{s}.pkl'), 'wb'))
        json.dump(dict(err=True), open(os.path.join(dd, 'formal_711040.err.json'), 'w'))
        old = S20; S20 = tmp
        try:
            try: load_formal('formal', 'epx', seeds); r1 = False
            except SystemExit as e: r1 = 'no peeking' in str(e)
            try: load_formal('formal', 'epx', seeds, final=True, block=32); r2 = False
            except SystemExit as e: r2 = 'fewer than' in str(e) or 'prefix' in str(e)          # 41 decided < 1600 valid: also refused with --final
            chk('incomplete data refused (formal; and --final with < 1600 valid)', r1 and r2)
            for s in seeds[41:]: pickle.dump(_fake_rec(rng, s), open(os.path.join(dd, f'formal_{s}.pkl'), 'wb'))
            recs, excl, used = load_formal('formal', 'epx', seeds); chk('complete data accepted; the .err.json seed is excluded from every condition', len(recs) == 63 and excl == [711040] and len(used) == 64)
            rs = sd_report('formal', 'epx'); chk('sd-only report holds only SDs / unstable shares / CPU / counts (no level, no estimate)', set(rs) == {'n_valid', 'n_error_seeds', 'seeds', 'sd_pp', 'unstable_share', 'cpu'} and all(('SD' not in k and True) for k in rs['sd_pp']) and not any(k.startswith(('est', 'mean_pp', 'level')) for k in rs))
        finally: S20 = old
    finally: shutil.rmtree(tmp, ignore_errors=True)
    # (5) the formal run refuses without the lock
    try: run_formal(); r = False
    except SystemExit as e: r = 'lock' in str(e).lower() or 'no peeking' in str(e)
    chk('run_formal refuses without a lock file (and on incomplete data)', r)
    print('\n'.join(msgs)); print('SELFTEST', 'ALL PASS' if ok else 'FAILED'); return ok
if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help'): sys.exit(__doc__)
    if a[0] == '--selftest': sys.exit(0 if selftest() else 1)
    if a[0] == 'formal': run_formal(final='--final' in a, block=int(a[a.index('--block') + 1]) if '--block' in a else 32)
    elif a[0] == 'sd':
        r = sd_report(a[1], a[a.index('--dir') + 1] if '--dir' in a else 'ep'); print(json.dumps(r, indent=1))
    elif a[0] == 'power':
        sdj = json.load(open(a[1]))['sd_pp']; sd = {'G': sdj['G (Mbar, fine hit06)'], 'Q2': sdj['Q2 H3-H1'], 'E': sdj['Q3 E'], 'D_NP': sdj['Q1 D_NP'], 'D_X': sdj['Q1 D_X'], 'D_P': sdj['Q1 D_P']}
        for n, r in power_table(sd).items(): print(n, {k: round(v, 2) for k, v in r.items()})
    else: sys.exit(__doc__)
