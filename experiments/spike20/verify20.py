"""spike20 verification of the formal program (all on already-seen follow-up seeds 707000+). usage (cwd = .scratch/s20/run):
  verify20.py check1 <n=5>     coarse conditions FS FM LS LM FSx4 of c20 vs the UNCHANGED c19.build_bundle19 (independent plan caches): bitwise scores, same executed outcomes, same selected candidate
  verify20.py check2 <n=3>     (a) N+ and N with noise scale 0 == S column bitwise in all three modes of both pools; (b) members = centre: M, X, P, X_iso columns == S column bitwise; (c) replay_x0 identities (fine == replay3_fine, zero noise == replay3, clip order);
                               (d) noise on: the 4 N+ replayed states differ from each other and from S;  (e) TP rollout (fine, true state, zero noise) vs the plant executed without noise ('b')
  verify20.py check2c <n=3>    chain state of the zero-noise plant vs fine / coarse replay
  verify20.py check3 <seed>    the same seed twice from scratch (two processes, fresh plan caches): every stored array identical
  verify20.py check4           noise-stream independence and leak checks
  verify20.py check5 <tag>     offline (stored pickles): pairwise hit-flip rate between the 4 columns of N+ / N / M / X / P ('noise_check' definition) next to the plant's different-noise-set value (18.5 %, spike17a)
  verify20.py check6           guards: pilot mode refuses formal seeds, formal mode refuses pilot seeds, enable_formal refuses without the lock file / with a wrong lock (scratch lock files only; never starts a formal run)"""
import sys, os, json, time, pickle, subprocess, numpy as np
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c20 as K
import analyze19 as AN
SEEDS5 = [707000, 707011, 707023, 707037, 707049]
def ref_episode(seed, names):
    """one episode of the UNCHANGED c19 code (build_bundle19 with a name subset) + every candidate executed. c19's own ProbeU (no true state)."""
    cal = K.K._calib(); cfg = cal['cfg_r0_dt4']; pr = K.probe_of_lest(); TN, AMPN = float(cfg['T']), float(cfg['amp']); amp = np.array([0.5, 0.5, 0.4]) * AMPN
    def builder(P, taus, Qm, Vm, dur, target): return K.K.build_bundle19(P, taus, Qm, Vm, dur, target, names, cfg, cal)
    def go(forced):
        K.reset_probe_globals(); K.INST[0] = 0; sc = K.scen(seed, 'abc', None); box = {}
        def fac(ctx): p = K.K.ProbeU(ctx, None, 'U', TN, amp); p.forced = forced; p.builder = builder; box['p'] = p; return p
        try: tr = K.run_episode(sc, fac, int(seed))
        except K._Done: return None, box['p']
        return K._metrics(sc, tr), box['p']
    _, p0 = go(None); rec = p0.rec; C = len(rec['cands']); succ = np.full(C, np.nan); dist = np.full(C, np.nan)
    for c in range(C): m, _ = go(rec['cands'][c]); succ[c], dist[c] = m['success'], m['min_dist']
    rec['succ'], rec['dist'] = succ, dist; return rec
def sel(rec, name, pool, agg):
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0); ids = np.asarray(c['pool']); n8 = c['n8']
    if pool == 'c8': S, ids = S[:n8], ids[:n8]
    j, _ = AN.argsel(S, agg); return int(ids[j])
def check1(n):
    names = ['FS', 'FM', 'FSx4', 'LS', 'LM']; rows = []; allok = True; t0 = time.time()
    for seed in SEEDS5[:n]:
        K.set_plan_dir(os.path.join(K.S20, 'plans_chk_ref19')); ref = ref_episode(seed, names)
        K.set_plan_dir(os.path.join(K.S20, 'plans_chk_c20')); cal = K.K._calib(); cfg = cal['cfg_r0_dt4']
        def builder(P, taus, Qm, Vm, dur, target): return K.build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, dict(groups={'orig'}))
        go, *_ = K.make_go(seed, builder); _, p0, _ = go(None); mine = p0.rec; C = len(mine['cands']); succ = np.full(C, np.nan); dist = np.full(C, np.nan)
        for c in range(C): m, _, _ = go(mine['cands'][c]); succ[c], dist[c] = m['success'], m['min_dist']
        mine['succ'], mine['dist'] = succ, dist; res = dict(seed=seed)
        for nm in names:
            a, b = ref['conds'][nm], mine['conds'][nm]; ca, cb = ref['cands'][a['pool']], mine['cands'][b['pool']]
            res[nm] = dict(cands=bool(np.array_equal(ca, cb)), **{k: bool(np.array_equal(a[k], b[k])) for k in ('S', 'Sraw', 'W', 'Wall', 'R', 'NF')},
                           succ=bool(np.array_equal(ref['succ'][a['pool']], mine['succ'][b['pool']])), dist=bool(np.array_equal(ref['dist'][a['pool']], mine['dist'][b['pool']])))
        pick = lambda r, nm, pool, agg: r['cands'][sel(r, nm, pool, agg)]
        for lab, nm, pool, agg in (('FS', 'FS', 'c8', 'cen'), ('FM8', 'FM', 'c8', 'hit06'), ('FM', 'FM', 'c11', 'hit06'), ('LS', 'LS', 'c8', 'cen'), ('LM8', 'LM', 'c8', 'max'), ('LM', 'LM', 'c11', 'max'), ('FSx4', 'FSx4', 'c11', 'cen')):
            ia, ib = sel(ref, nm, pool, agg), sel(mine, nm, pool, agg); res['sel_' + lab] = dict(same_candidate=bool(np.array_equal(ref['cands'][ia], mine['cands'][ib])), succ=(float(ref['succ'][ia]), float(mine['succ'][ib])), dist_equal=bool(ref['dist'][ia] == mine['dist'][ib]))
        ok = all(v for nm in names for v in res[nm].values()) and all(v['same_candidate'] and v['succ'][0] == v['succ'][1] and v['dist_equal'] for k, v in res.items() if k.startswith('sel_')); res['ALL_IDENTICAL'] = ok; allok &= ok; rows.append(res)
        print(json.dumps(res), f'[{time.time() - t0:.0f}s]', flush=True)
    print('CHECK1 seeds', SEEDS5[:n], 'ALL IDENTICAL =', allok); K.set_plan_dir(K.PLD20); return rows
def _cols_equal(c, name_rules, mode, pools=('F', 'L')):
    """every column of every rule of the condition list equals the first column of S of the same pool and mode (bitwise): returns dict name -> bool"""
    out = {}
    for pn in pools:
        S0 = c[f'{pn}.S|{mode}']['S'][:, 0]
        for rule in name_rules:
            nm = f'{pn}.{rule}|{mode}'
            if nm in c: out[nm] = bool(all(np.array_equal(c[nm]['S'][:, k], S0) for k in range(c[nm]['S'].shape[1])) and np.array_equal(c[nm]['pool'], c[f'{pn}.S|{mode}']['pool']))
    return out
def check2(n):
    out = []; cal = K.K._calib(); cfg = cal['cfg_r0_dt4']
    for seed in SEEDS5[:n]:
        box = {}
        def builder(P, taus, Qm, Vm, dur, target):
            r0 = K.build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, dict(groups={'main', 'sens', 'extra'}, noise_scale=0.0))                      # (a) zero scoring noise
            r1 = K.build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, dict(groups={'main', 'sens', 'extra'}, members_eq_centre=True))                  # (b) members = centre (noise on: N+ / N excluded below)
            box['r0'], box['r1'] = r0, r1
            # (c) replay identities at this probe
            ctx = P.ctx; th = r0['cen']['R0']; n_ = ctx.robot.n; ident = {}
            xc = K.c10b.replay3(ctx, th, P.pq0, taus)[2]; xf = K.replay3_fine(ctx, th, P.pq0, taus)[2]; z = (np.zeros(n_), np.zeros((len(taus), n_)))
            eq = lambda a, b: bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
            ident['coarse_none_vs_replay3'] = eq(K.replay_x0(ctx, th, P.pq0, taus), xc); ident['fine_none_vs_replay3_fine'] = eq(K.replay_x0(ctx, th, P.pq0, taus, fine=True), xf)
            ident['coarse_zero_noise_vs_replay3'] = eq(K.replay_x0(ctx, th, P.pq0, taus, False, z), xc); ident['fine_zero_noise_vs_replay3_fine'] = eq(K.replay_x0(ctx, th, P.pq0, taus, True, z), xf)
            lim = ctx.tau_limit; tl = np.full((len(taus), n_), lim); big = (np.zeros(n_), np.full((len(taus), n_), 5.0)); ident['clip_after_noise(+limit torque, +5 Nm noise == no noise)'] = eq(K.replay_x0(ctx, th, P.pq0, tl, True, big), K.replay_x0(ctx, th, P.pq0, tl, True, None))
            ident['clip_is_needed(+0.9 limit torque, +5 Nm noise != no noise)'] = not eq(K.replay_x0(ctx, th, P.pq0, 0.9 * tl, True, big), K.replay_x0(ctx, th, P.pq0, 0.9 * tl, True, None))
            xs = [K.replay_x0(ctx, th, P.pq0, taus, True, K.probe_noise(seed, k, n_, len(taus))) for k in range(4)]; pq = [np.abs(xs[i][0] - xs[j][0]).max() for i in range(4) for j in range(i + 1, 4)]
            ident['noisy_states_differ_from_each_other_and_from_S'] = bool(min(pq) > 0 and all(np.abs(x[0] - xf[0]).max() > 0 for x in xs)); ident['max_abs_qpos_diff_noisy_vs_S'] = float(max(np.abs(x[0] - xf[0]).max() for x in xs))
            box['ident'] = ident; return r0
        go, *_ = K.make_go(seed, builder); _, p0, _ = go(None); r0, r1 = box['r0'], box['r1']; row = dict(seed=seed, used_true=r0['used_true'])
        for mode in ('fine', 'fcr', 'coarse'):
            a = _cols_equal(r0['conds'], ('NP', 'N'), mode); b = _cols_equal(r1['conds'], ('M', 'X', 'P', 'Xi'), mode)
            row[f'a_zero_noise_all_rules_equal_S|{mode}'] = a; row[f'b_members_eq_centre|{mode}'] = b
        # picks: with zero noise N+ / N pick the S candidate; with members = centre M / X / P / X_iso (hit06) pick the S candidate too
        pk = lambda c, agg: AN.argsel(np.minimum(c['S'], 1.0), agg)[0]
        row['a_same_pick'] = {nm: bool(pk(c, 'hit06') == pk(dict(S=c['S'][:, :1]), 'cen')) for nm, c in r0['conds'].items() if nm.split('|')[0][2:] in ('NP', 'N')}
        row['b_same_pick'] = {nm: bool(pk(c, 'hit06') == pk(dict(S=c['S'][:, :1]), 'cen')) for nm, c in r1['conds'].items() if nm.split('|')[0][2:] in ('M', 'X', 'P', 'Xi')}
        row['c_replay_identities'] = box['ident']
        # (d) noise on: the N+ columns differ from each other (not trivially equal) -- from a normal build
        out.append(row); print(json.dumps(row), flush=True)
    flat = []
    for row in out:
        for k, v in row.items():
            if k.startswith(('a_', 'b_', 'c_')):
                for vv in v.values():
                    if isinstance(vv, dict): flat += list(vv.values())
                    elif isinstance(vv, bool): flat.append(vv)
    flat += [not row['used_true'] for row in out]; print('CHECK2 (a,b,c) all true =', all(flat), '; n flags', len(flat))
    # (e) TP vs plant, zero noise ('b': per-link mass + friction, no sensor / actuation noise), same chain-state: the true plant state at the start of the swing
    for seed in SEEDS5[:n]:
        box = {}
        def builder(P, taus, Qm, Vm, dur, target):
            th = np.asarray(K.true_theta(seed, 'abc', None), float); x0 = (np.array(P.true_state[0], float), np.array(P.true_state[1], float)); im = K.Tuned3S20(P.ctx, th, x0, dur, P.qp, P.qv); im.reset(seed)
            im2 = K.Tuned3S20(P.ctx, th, K.replay3(P.ctx, th, P.pq0, taus)[2], dur, P.qp, P.qv); im2.reset(seed); picked = K.get_picked20(im, P.q0, target); box.update(im=im, im2=im2, q0=P.q0.copy(), target=np.asarray(target, float).copy(), picked=picked, n=P.ctx.robot.n, npr=P.n_pr); return dict(cands=picked)
        go, *_ = K.make_go(seed, builder, 'b'); _, p0, _ = go(None); picked = box['picked']; n_ = box['n']; r_hit = box['im'].ctx.task_info['r_hit']
        for ci, x in enumerate(picked):
            Qk = x.reshape(4, n_); m, p, tr = go(Qk); tip = np.vstack([tr.channels['whip_tip'], tr.final['channels']['whip_tip'][None]]); tgt = tr.channels['target'][0]; dp = np.linalg.norm(tip - tgt, axis=1)[box['npr'] + 1:]
            row = dict(seed=seed, part='e', cand=ci, plant_success=m['success'], plant_n=len(dp), plant_min=float(dp.min()))
            for lab, im, kw in (('fine_state_true', box['im'], dict(fine=True)), ('coarse_state_true', box['im'], dict(fine=False)), ('fine_roll_coarse_replay_state', box['im2'], dict(fine=True))):
                v = im.rollout(box['q0'], Qk, box['target'], early=False, trace=True, **kw); trc = im.trace; L = min(len(trc), len(dp))
                row[lab] = dict(max_abs_diff_trace=float(np.abs(trc[:L] - dp[:L]).max()), min_prefix_diff=float(trc[:L].min() - dp[:L].min()), model_min_full=float(trc.min()), model_hit=bool((trc < r_hit).any()), n=len(trc))
            out.append(row); print(json.dumps(row), flush=True)
    return out
def check2c(n):
    """chain state at the start of the swing in the ZERO-NOISE plant ('b'): replayed with the true theta at the model step / at the plant step vs the true plant state; then the TP rollout (fine, no early stop, true theta) started from each of the two replayed states vs the plant trace (8 random-knot candidates, no CMA)"""
    out = []
    for seed in SEEDS5[:n]:
        box = {}
        def builder(P, taus, Qm, Vm, dur, target):
            th = np.asarray(K.true_theta(seed, 'abc', None), float); xs = P.true_state; nn = P.ctx.robot.n
            xc = K.replay3(P.ctx, th, P.pq0, taus)[2]; xf = K.replay3_fine(P.ctx, th, P.pq0, taus)[2]
            box.update(th=th, q0=P.q0.copy(), target=np.asarray(target, float).copy(), n=nn, npr=P.n_pr, dur=dur, ctx=P.ctx, qp=P.qp, qv=P.qv, xs=xs, xc=xc, xf=xf); return dict(cands=None)
        go, *_ = K.make_go(seed, builder, 'b'); go(None); xs, xc, xf = box['xs'], box['xc'], box['xf']; n_ = box['n']
        d = lambda a, b: dict(qpos=float(np.abs(a[0] - b[0]).max()), qvel=float(np.abs(a[1] - b[1]).max()), arm_qpos=float(np.abs(a[0][:n_] - b[0][:n_]).max()))
        rng = np.random.default_rng(seed + 5); cands = [np.clip(box['q0'][None] + rng.normal(0, 0.8, (4, n_)), K.WT.Q_LO, K.WT.Q_HI) for _ in range(6)]
        ims = {k: K.Tuned3S20(box['ctx'], box['th'], x0, box['dur'], box['qp'], box['qv']) for k, x0 in (('true_state', xs), ('fine_replay', xf), ('coarse_replay', xc))}
        for im in ims.values(): im.reset(seed)
        row = dict(seed=seed, state_diff_fine_replay_vs_plant=d(xf, xs), state_diff_coarse_replay_vs_plant=d(xc, xs), cand={})
        for ci, Qk in enumerate(cands):
            m, p, tr = go(Qk); tip = np.vstack([tr.channels['whip_tip'], tr.final['channels']['whip_tip'][None]]); dp = np.linalg.norm(tip - tr.channels['target'][0], axis=1)[box['npr'] + 1:]; r = {}
            for k, im in ims.items():
                im.rollout(box['q0'], Qk, box['target'], fine=True, early=False, trace=True); trc = im.trace; L = min(len(trc), len(dp)); r[k] = dict(max_abs_diff_trace=float(np.abs(trc[:L] - dp[:L]).max()), min_prefix_diff=float(trc[:L].min() - dp[:L].min()))
            row['cand'][ci] = r
        out.append(row); print(json.dumps(row), flush=True)
    for k in ('true_state', 'fine_replay', 'coarse_replay'):
        mx = [c[k]['max_abs_diff_trace'] for r in out for c in r['cand'].values()]; mn = [abs(c[k]['min_prefix_diff']) for r in out for c in r['cand'].values()]; print('CHECK2c', k, 'n', len(mx), 'trace diff median %.2e max %.2e' % (np.median(mx), max(mx)), '| min-dist diff median %.2e max %.2e' % (np.median(mn), max(mn)))
    return out
def check3(seed):
    res = []
    for k in (1, 2):
        env = dict(os.environ, S20_EP=f'ep_chk3_{k}', S20_PLANS=f'plans_chk3_{k}'); r = subprocess.run([sys.executable, '-c', f"import sys; sys.path.insert(0, '{os.path.dirname(os.path.abspath(__file__))}'); import c20 as K; r = K.run_seed20(({seed}, 'chk3', dict())); print('cpu', r['cpu']['total'])"], env=env, capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-500:], flush=True)
        res.append(pickle.load(open(os.path.join(K.S20, f'ep_chk3_{k}', f'chk3_{seed}.pkl'), 'rb')))
    a, b = res; bad = []
    def cmp(x, y, path):
        if isinstance(x, dict):
            for kk in x:
                if kk == 'cpu' or kk == 'exec_cpu': continue
                cmp(x[kk], y[kk], path + '/' + str(kk))
        elif isinstance(x, (list, tuple)):
            for i, (u, v) in enumerate(zip(x, y)): cmp(u, v, path + f'[{i}]')
        else:
            xa, ya = np.asarray(x), np.asarray(y)
            if xa.dtype == object: return
            if not np.array_equal(xa, ya): bad.append(path)
    cmp(a, b, ''); print('CHECK3 seed', seed, 'arrays that differ:', bad if bad else 'NONE (everything identical except CPU timings)'); return bad
def check4():
    seed = 707003; out = {}
    pa, pb = K.plant_rngs(seed); da = np.concatenate([pa.standard_normal(3000), pb.standard_normal(3000)]); out['plant_streams_first_6000'] = da.size
    allx = {}
    for k in range(4):
        rs, ra = K.noise_rngs(seed, k); bq, bt = K.probe_noise(seed, k, 3, 120)                    # swing sensor / swing actuator / probe q0 (3 values) / probe torque (120 x 3)
        x = np.concatenate([rs.standard_normal(3000), ra.standard_normal(3000)]); allx[k] = x
        out[f'k{k}'] = dict(shared_values_swing_vs_plant=int(np.intersect1d(x, da).size), corr_sensor_vs_plant_sensor=float(np.corrcoef(x[:3000], da[:3000])[0, 1]), corr_act_vs_plant_act=float(np.corrcoef(x[3000:], da[3000:])[0, 1]))
        pr = np.concatenate([np.random.default_rng(np.random.SeedSequence([seed, 20201, k, 2])).standard_normal(3000), np.random.default_rng(np.random.SeedSequence([seed, 20201, k, 3])).standard_normal(3000)])
        out[f'k{k}']['probe_streams_shared_values_with_plant'] = int(np.intersect1d(pr, da).size); out[f'k{k}']['probe_streams_shared_values_with_swing_streams_same_k'] = int(np.intersect1d(pr, x).size)
        out[f'k{k}']['probe_vs_swing_max_abs_corr'] = float(max(abs(np.corrcoef(pr[i * 3000:(i + 1) * 3000], x[j * 3000:(j + 1) * 3000])[0, 1]) for i in (0, 1) for j in (0, 1)))
        out[f'k{k}']['probe_noise_scaled_check'] = dict(q0_sd_unit=float(np.std(K.probe_noise(seed, k, 3000, 1)[0]) / K.SIGQ), tau_sd_unit=float(np.std(K.probe_noise(seed, k, 3, 20000)[1]) / K.SIGA_MID))
    out['shared_values_between_draws_k'] = int(sum(np.intersect1d(allx[i], allx[j]).size for i in range(4) for j in range(i + 1, 4)))
    out['entropy_scoring'] = [int(seed), 20201, 'k', '0|1 swing sensor|actuator, 2|3 probe torque|q0']; out['entropy_plant'] = [int(seed), 1011, 1012]
    out['reproducible'] = bool(np.array_equal(K.noise_rngs(seed, 0)[0].standard_normal(5), K.noise_rngs(seed, 0)[0].standard_normal(5)) and np.array_equal(K.probe_noise(seed, 1, 3, 10)[1], K.probe_noise(seed, 1, 3, 10)[1]))
    out['k_streams_differ'] = bool(not np.array_equal(K.noise_rngs(seed, 0)[0].standard_normal(5), K.noise_rngs(seed, 1)[0].standard_normal(5)) and not np.array_equal(K.probe_noise(seed, 0, 3, 10)[1], K.probe_noise(seed, 1, 3, 10)[1]))
    # leak test: while the NON-TP groups are built, c10b.draw_real (the only source of act_sigma / fric / mass factors) and every true_theta alias raise, and the true parameters / the plant state are never read
    cal = K.K._calib(); cfg = cal['cfg_r0_dt4']; orig = (K.c10b.draw_real, K.true_theta, K.c10b.true_theta); seen = {}
    def builder(P, taus, Qm, Vm, dur, target):
        def boom(*a, **k): raise RuntimeError('LEAK: draw_real / true_theta called while building a non-T condition')
        K.c10b.draw_real = boom; K.true_theta = boom; K.c10b.true_theta = boom
        try: r = K.build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, dict(groups={'orig', 'x4', 'main', 'sens', 'extra', 'H'}))
        finally: K.c10b.draw_real, K.true_theta, K.c10b.true_theta = orig
        seen['used_true'] = r['used_true']; seen['conds'] = sorted(r['conds']); return r
    go, *_ = K.make_go(seed, builder); go(None); out['nonT_build_used_true'] = seen['used_true']; out['nonT_n_conds'] = len(seen['conds'])
    cap = {}
    def builder2(P, taus, Qm, Vm, dur, target): r = K.build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, dict(groups={'tp'})); cap['u'] = r['used_true']; return r
    go2, *_ = K.make_go(seed, builder2); go2(None); out['T_build_used_true'] = cap['u']
    out['PASS'] = bool(out['reproducible'] and out['k_streams_differ'] and out['shared_values_between_draws_k'] == 0 and all(out[f'k{k}']['shared_values_swing_vs_plant'] == 0 and out[f'k{k}']['probe_streams_shared_values_with_plant'] == 0 and out[f'k{k}']['probe_streams_shared_values_with_swing_streams_same_k'] == 0 for k in range(4)) and out['nonT_build_used_true'] == [] and 'theta' in out['T_build_used_true'])
    print('CHECK4', json.dumps(out, indent=1)); return out
def check5(tag, dirname='ep'):
    """offline: pairwise hit-flip rate between the columns of a rule over the 11-candidate pools (hit = S < thr); compare with the plant's flip rate under a different noise set (18.5 %, results/spike17a/table.md)"""
    import glob; fs = sorted(glob.glob(os.path.join(K.S20, dirname, f'{tag}_*.pkl'))); recs = [pickle.load(open(f, 'rb')) for f in fs]; out = {}
    for thr in (0.06, 0.08):
        for rule in ('NP', 'N', 'M', 'X', 'P', 'Xi'):
            for pn in ('F', 'L'):
                S = np.concatenate([np.minimum(r['conds'][f'{pn}.{rule}|fine']['S'], 1.0) for r in recs if f'{pn}.{rule}|fine' in r['conds']]); h = S < thr; k = S.shape[1]
                out[f'thr{thr}|{pn}.{rule}'] = float(np.mean([np.mean(h[:, i] != h[:, j]) for i in range(k) for j in range(i + 1, k)]))
    print('CHECK5 pairwise hit-flip rate between columns (fine mode, %d episodes); plant different-noise-set flip rate for reference: 0.185' % len(recs)); print(json.dumps(out, indent=1)); return out
def check6():
    """guards without starting any run: (1) pilot mode refuses 711000 / 712999 / 710000 / 706999 / 707500 and allows 707000 / 707499; (2) enable_formal refuses (SystemExit) with no lock file, with a lock file whose card / file hashes do not match, and with a lock file in the repo's default place missing;
    (3) run20.py formal without the lock refuses; the real lock path is never created."""
    out = {}; real = K.LOCK20; out['real_lock_exists_before'] = os.path.exists(real)
    def tryg(s):
        try: K.guard20(s); return 'allowed'
        except AssertionError: return 'refused'
    out['pilot_guard'] = {s: tryg(s) for s in (706999, 707000, 707499, 707500, 710000, 711000, 712999, 1000, 40000)}
    try: K.c10b.guard([711000], ()); out['c10b_guard_711000'] = 'allowed'
    except AssertionError: out['c10b_guard_711000'] = 'refused'
    import lock20, json as J; sc = os.path.join(K.S20, 'fake_locks'); os.makedirs(sc, exist_ok=True)
    def refuses(lp, **kw):
        try: K.enable_formal(lp, **kw); return 'ENABLED (BAD)'
        except SystemExit as e: return 'refused: ' + str(e)[:160].replace('\n', ' | ')
    out['enable_formal_no_lock_file'] = refuses(os.path.join(sc, 'does_not_exist.json')); out['guard_still_pilot_after_refusals'] = tryg(711000)
    bad = os.path.join(sc, 'bad_lock.json'); J.dump(dict(commit='0' * 40, card_sha256='0' * 64, inputs_sha256='0' * 64, files={'spike20/c20.py': '0' * 64}, card_head='## v12'), open(bad, 'w')); out['enable_formal_wrong_lock'] = refuses(bad)
    out['enable_formal_default_path'] = refuses(None); out['verify_default_path_errors'] = lock20.verify()[:2]
    # hash-level tests with a SCRATCH card file and scratch lock files (lock20.CARD_FILE is redirected to .scratch; the real card file and the real lock path are never touched)
    real_card = lock20.CARD_FILE; lock20.CARD_FILE = '.scratch/s20/fake_locks/card.md'
    try:
        open(os.path.join(K.ROOT, lock20.CARD_FILE), 'w').write('# x\n\n## v12 card\ntext A\n\n## v13 other\n'); good = os.path.join(sc, 'good_lock.json')
        if os.path.exists(good): os.remove(good)
        lock20.write(good, min_lines=1); e1 = lock20.verify(good); hash_errs = [x for x in e1 if x.startswith(('card section', 'input listing')) or 'input file(s) differ' in x]; out['fresh_lock_hash_errors'] = hash_errs; out['fresh_lock_other_errors'] = [x[:90] for x in e1 if x not in hash_errs]
        out['fresh_lock_write_twice_refused'] = False
        try: lock20.write(good, min_lines=1)
        except SystemExit: out['fresh_lock_write_twice_refused'] = True
        open(os.path.join(K.ROOT, lock20.CARD_FILE), 'w').write('# x\n\n## v12 card\ntext B\n\n## v13 other\n'); out['card_edited'] = [x for x in lock20.verify(good) if x.startswith('card section')]
        open(os.path.join(K.ROOT, lock20.CARD_FILE), 'w').write('# x\n\n## v12 card\ntext A\n\n## v13 other changed\n'); out['other_section_edit_ignored'] = not [x for x in lock20.verify(good) if x.startswith('card section')]
        L = json.load(open(good)); k = sorted(L['files'])[0]; L['files'][k] = '1' * 64; tam = os.path.join(sc, 'tampered_lock.json'); json.dump(L, open(tam, 'w')); out['tampered_file_hash'] = [x[:140] for x in lock20.verify(tam) if 'input file(s) differ' in x]
    finally: lock20.CARD_FILE = real_card
    out['real_lock_exists_after'] = os.path.exists(real); out['guard_still_pilot_at_end'] = tryg(711000)
    out['PASS'] = bool(not out['real_lock_exists_before'] and not out['real_lock_exists_after'] and out['pilot_guard'][711000] == 'refused' and out['pilot_guard'][707000] == 'allowed' and out['enable_formal_no_lock_file'].startswith('refused') and out['enable_formal_wrong_lock'].startswith('refused')
                       and out['enable_formal_default_path'].startswith('refused') and out['guard_still_pilot_at_end'] == 'refused' and out['c10b_guard_711000'] == 'refused' and not out['fresh_lock_hash_errors'] and out['fresh_lock_write_twice_refused'] and bool(out['card_edited']) and out['other_section_edit_ignored'] and bool(out['tampered_file_hash']))
    print('CHECK6', json.dumps(out, indent=1)); return out
if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'check1': check1(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    elif w == 'check2': check2(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif w == 'check2c': check2c(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif w == 'check3': check3(int(sys.argv[2]))
    elif w == 'check4': check4()
    elif w == 'check5': check5(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'ep')
    elif w == 'check6': check6()
