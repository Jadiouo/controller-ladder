"""spike19 shared code: fresh-seed replication of the 2x2 (rule x estimator) on the whip, plus mechanism tests:
optimiser's curse / model exploitation, unstable rollouts in scoring, R0 retuned at the SAME plant step as the evaluation (dt/4),
an equal-compute baseline (4x CMA-ES population / 4x generations, centre-only scoring) and planner-seed noise.
Reuses spike15c/15d/17a ideas and the unchanged pipeline modules (c10b, c13, c14, c15c, c15d, cls15d). Nothing is changed in any existing spike; the code of spike17a is COPIED (not imported)
so that importing this module never touches .scratch/s17a or results/spike17a.

One worker call = ONE seed = every condition on the SAME episode (same true plant, same noise streams), so all comparisons are paired. Names (2x2 uses the paper's definitions):
  FS      R0 (T-adapt3-full, retuned at dt/4 = results/spike19/calib.json), centre-only scoring, pool c8                              = 'single estimate, fitted'
  FM      FS centre + 3 Laplace members (w=1, same prior as C-ens), pool c11 (= c8 + each member's own best plan), aggregator hit06     = C-ens as defined in spike15d (LAP/c11/M3c/hit06)
  LS      learned centre (mean theta of the 3 frozen L-dec4 nets), centre-only, pool c8                                                 = L-ens
  LM      learned centre + the 3 nets as members, pool c11, aggregator max                                                              = B as defined in spike15c (c11/M3c/max)
  FS-old  the ordinary R0 episode with the OLD configuration (tuned at dt/2; results/spike10b/tune_full.json), run through c10b.run10
  FSpop4 / FSrst4   FS centre, CMA-ES population x4 (lam 24 -> 96) / restarts x4 (2 -> 8); centre-only scoring, pool = the 8 stage-1 candidates of that run (x4 generations was tested in the smoke and is a no-op: early stop)
  FSps2 / LSps2     FS / LS with another CMA planner seed (seed + 2000003), same fit / same centre
  FM.k2 / FM.k3     the SAME 11 candidates of FM scored in a second / third independent Laplace member draw (curse measurement, held-out model rules)
  FMs, FMs.k2, FMs.k3   the same 11 candidates scored in three independent draws of SMALL Laplace members (x0.1 width: nearly centre-accurate, never used to generate a candidate): the clean held-out models of the mechanism test
  FSx4 / FMx4       the CPU-matched baseline (spike17a's F): FS + 3 further complete plannings with other CMA seeds, pool c11, centre score only / the same 11 candidates scored FM-style (spike17a's Fm)
  FMpop4            pop4 candidates scored in FM's centre + k0 members (descriptive)
  R1, R1i2.k0/k2, R1i1.k0/k2   true-parameter centre (+ isotropic members of the size of the Laplace spread (sigma_C2) / of the learned spread (sigma_C); two independent draws)  (curse at a centre without parameter error)
Every (candidate, model) scoring is recorded with MuJoCo warning counts, reset flag, non-finite flag and the raw (unclipped) score. Every candidate is EXECUTED once on the true plant.
Seeds: only CAL 1000-1049 / 2000-2149 (smoke, tuning) and the fresh block NEW19 = 710000-710799 (800 seeds). Never TEST 0-49 / TEST-B/C/D / HOLD / 707000-707499 (guard19).
The whole point of the experiment is dt/4 for R0 AND the plant: SUBF is asserted to be 4 (an inherited SUBF=2 in the shell would silently change every result).
Plan caches: .scratch/s19/plans (the lam / restarts variants live in plans/var_lam96, plans/var_rst8 and also carry the setting in the model key). Run with cwd = .scratch/s19/run (MuJoCo writes MUJOCO_LOG.TXT in cwd)."""
import sys, os, json, time, pickle, hashlib, numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
for d in ('spike15d', 'spike15c'): sys.path.insert(0, os.path.join(ROOT, d))
import c15d, c15c, cls15d, c13, c14, c10b
from c15c import *                                  # r10b/c10b/c14 names: Probe3, Tuned3S, replay3, scen, pkey, run_episode, episode_metrics, INST, probe_of_lest, reset_probe_globals, run10, ...
import arena.controllers.whip_teacher as WT
from scipy.optimize import least_squares
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
S19 = os.path.join(ROOT, '.scratch/s19'); RES19 = os.path.join(ROOT, 'results/spike19'); EPD = os.path.join(S19, 'ep'); PLD = os.path.join(S19, os.environ.get('S19_PLANS', 'plans'))
for d in (S19, RES19, EPD, PLD): os.makedirs(d, exist_ok=True)
# ------------------------------------------------------------------------------------------------ seeds and guard
CAL19 = list(range(1000, 1050)) + list(range(2000, 2150)); NEW19 = list(range(710000, 710800))
SETS19 = dict(cal=CAL19, smoke=CAL19[:5], new=NEW19)
def guard19(seed):
    s = int(seed); ok = (1000 <= s < 1050) or (2000 <= s < 2150) or (710000 <= s <= 710799)
    assert ok, f'seed {s} not allowed in spike19 (CAL 1000-1049 / 2000-2149 for smoke and tuning, 710000-710799 for the experiment; never TEST 0-49 / TEST-B / TEST-C / TEST-D / HOLD / 707000-707499)'
for _m in (c15c, c15d, cls15d): _m.guard15c = guard19; _m.guard15d = guard19
c13.guard13 = guard19; c14.guard14 = guard19; c13.ALLOW = ((710000, 710799),)
def _guard10(seeds, allow=()):
    for s in np.atleast_1d(seeds): guard19(s)                 # c10b.guard lets every seed >= 1000 through (HOLD, TEST-B/C/D): replace it
c10b.guard = _guard10
# ------------------------------------------------------------------------------------------------ cache redirect (writes only under .scratch/s19)
for _m in list(sys.modules.values()):
    if _m is not None and getattr(_m, 'PL', None) == c10b.PL: _m.PL = PLD
import c9b
assert c10b.SUBF == 4, f'SUBF must be 4 (plant step dt/4), is {c10b.SUBF}: unset the SUBF environment variable'
for _m in list(sys.modules.values()):
    if _m is not None and getattr(_m, 'PLANS', None) == getattr(c9b, 'PLANS', object()): _m.PLANS = PLD
# ------------------------------------------------------------------------------------------------ constants fixed in the card
PS2 = 2000003                                        # planner-seed offset for FSps2 / LSps2
POP_LAM, RST_N = 96, 8                               # 4 x the default lam = 24 / 4 x the default restarts = 2 (arena/controllers/whip_teacher.py:146). 4 x generations is a no-op: CMA-ES stops early (f.min() < 0.01), see smoke_report
CAL_JSON = os.environ.get('S19_CALIB', os.path.join(RES19, 'calib.json'))
def _calib(): return json.load(open(CAL_JSON))
CFG_OLD = cls15d.CFG                                 # results/spike10b/tune_full.json['chosen'] (tuned at plant step dt/2, evaluated at dt/4)
PSD_X = cls15d.PSD_X                                 # generative prior sd in x-space (spike15d constants)
LOX, HIX, XS = pm_spec('full')
def th2x(th): th = np.asarray(th, float); return np.concatenate([th[:1], np.log(th[1:11]), [np.log(th[11])], [th[12] * 1e3]])
def x2th(x): return unpack('full', np.asarray(x, float))
def clipx(x): return np.clip(x, LOX + 1e-9, HIX - 1e-9)
def members_x(xc, offs): return np.stack([x2th(clipx(xc + o)) for o in offs])          # (3,13) theta
def th2x_rows(TH): return np.stack([th2x(t) for t in TH])
# ------------------------------------------------------------------------------------------------ R0 fit + Laplace (spike17a ens_fit17 with the config as a parameter and without the 8 unused extra starts)
def ens_fit19(ctx, q0, taus, Qm, Vm, key, cfg):
    """Same estimator as c10b.fit3 (pm = full): grid -> best `nstart` grid points -> progressive-prefix robust least squares; the centre is the best of those starts.
    Additionally the Gauss-Newton Laplace approximation at the centre (identical to spike15d / spike17a: Sigma = (J^T J + diag(1/PSD_X^2))^-1) and 9 offsets Z L^T (three member draws).
    spike17a also ran 8 further starts whose results were never used (the centre was argmin over the first 4); they are dropped here, the centre is bit-identical (checked on CAL, see smoke_report)."""
    pm = 'full'; lo, hi, xs = pm_spec(pm); sq, sv = cfg['sq'], cfg['sv']; preg = cfg.get('preg', 0.0); fr_sd = cfg.get('fr_sd', 0.0); n = len(taus)
    def res_T(x, T):
        try: Q, V, _ = replay3(ctx, unpack(pm, x), q0, taus[:T])
        except Exception: return np.full(T * 6 + NL + (1 if fr_sd else 0), 1e3)
        r = [((Q - Qm[:T]) / sq).ravel(), ((V - Vm[:T]) / sv).ravel(), preg * (x[1:11] - x[1:11].mean()) / 0.3]
        if fr_sd: r.append(np.array([(x[12] - 2.0) / fr_sd]))
        return np.nan_to_num(np.concatenate(r), nan=1e3, posinf=1e3, neginf=-1e3).clip(-1e3, 1e3)
    Ts = [max(5, int(round(f * n))) for f in cfg['prefixes']]; ng = cfg['ngrid']
    g = [np.linspace(BOX['ls'][0], BOX['ls'][1], ng), np.linspace(-1.2, 1.2, ng), np.linspace(-2.0, 2.0, ng)]
    pts = [np.array([a] + [b] * NL + [c, 2.0]) for a in g[0] for b in g[1] for c in g[2]]
    cs = np.array([0.5 * (res_T(p, Ts[0]) ** 2).sum() for p in pts]); order = np.argsort(cs); starts = [pts[j] for j in order[:cfg['nstart']]]
    X, C, J = [], [], []
    for x in starts:
        for T in Ts:
            r = least_squares(res_T, np.clip(x, lo + 1e-9, hi - 1e-9), args=(T,), bounds=(lo, hi), x_scale=xs, diff_step=1e-3, max_nfev=cfg.get('nfev', 30), loss=cfg['loss'], f_scale=cfg.get('f_scale', 1.0)); x = r.x
        X.append(r.x); C.append(r.cost); J.append(r.jac)
    ib = int(np.argmin(C)); xc = X[ib]
    Jb = J[ib]; Hh = Jb.T @ Jb + np.diag(1.0 / PSD_X ** 2); Sig = np.linalg.inv(Hh); Sig = 0.5 * (Sig + Sig.T); L = np.linalg.cholesky(Sig + 1e-12 * np.eye(13))
    r2 = np.random.default_rng(int(key[8:16], 16)); Z = r2.standard_normal((9, 13)); OFF = Z @ L.T
    return dict(center=unpack(pm, xc), xc=xc, off_all=OFF, lap_sd=np.sqrt(np.diag(Sig)), ib=ib, cost=float(C[ib]))
# ------------------------------------------------------------------------------------------------ learned nets (3 frozen L-dec4), CPU, one episode at a time
_NETS = []
def nets_theta(q0, taus, Qm, Vm, Q0n, V0n):
    import torch; import nn_train as N
    if not _NETS:
        torch.set_num_threads(1)
        for mi in range(3):
            M = torch.load(os.path.join(ROOT, 'results/spike15c/models', f'model_r15dec4_s{mi}.pt'), map_location='cpu', weights_only=False)
            net = N.GRUNet(18, M['H']); net.load_state_dict(M['sd']); net.eval(); _NETS.append((M, net))
    D = dict(q0=q0[None], taus=taus[None], Qm=Qm[None], Vm=Vm[None], Q0n=Q0n[None], V0n=V0n[None]); X = N.seq_feats(D); out = []
    for M, net in _NETS:
        with torch.no_grad(): Y = net(torch.from_numpy(((X - M['mu']) / M['sd_in']).astype(np.float32))).numpy().astype(np.float64) * M['ysd'] + M['ymu']
        out.append(N.y_to_theta(Y)[0])
    return np.stack(out)
# ------------------------------------------------------------------------------------------------ instrumented closed-loop scoring (numerically identical to c9b.TunedS._closed_loop, plus a record)
UNSTABLE = [mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL]
def _wcount(d): return int(sum(int(d.warning[int(w)].number) for w in UNSTABLE)), int(sum(int(d.warning[i].number) for i in range(len(d.warning))))
class Tuned3SI(Tuned3S):
    """Tuned3S whose closed-loop score also records, in self.last, (unstable-warning count, all-warning count, reset flag, non-finite flag). Return values are those of the original."""
    last = None
    def _closed_loop(self, q0, Qk, target):
        ctx, info = self.ctx, self.ctx.task_info; m = ctx.make_model(); d = mujoco.MjData(m); n = ctx.robot.n; nf = False
        d.qpos[:] = self.x0[0]; d.qvel[:] = self.x0[1]; mujoco.mj_forward(m, d); sid = m.site('whip_tip').id; arm = self.model; dmin = np.inf
        steps = int(round(info['duration'] / ctx.dt)); t = np.arange(steps) * ctx.dt; qr, qdr, qddr = WT.spline_traj(q0, Qk, t); sub = int(round(ctx.dt / m.opt.timestep))
        for k in range(steps):
            q, qd = d.qpos[:n].copy(), d.qvel[:n].copy(); v = qddr[k] + self.Kp * (qr[k] - q) + self.Kd * (qdr[k] - qd)
            d.ctrl[:n] = np.clip(arm.inverse(q, qd, v), -ctx.tau_limit, ctx.tau_limit); tb = d.time
            for _ in range(sub): mujoco.mj_step(m, d)
            if d.time < tb:
                wu, wa = _wcount(d); self.last = (wu, wa, True, nf); return float('inf')
            dist = float(np.linalg.norm(d.site_xpos[sid][[0, 2]] - target))
            if not np.isfinite(dist): nf = True
            dmin = min(dmin, dist)
            if dmin < info['r_hit'] * 0.5: break
        wu, wa = _wcount(d); self.last = (wu, wa, False, nf); return dmin
def get_picked19(inner, q0, target, d=None):
    """stage-1 candidates of a model (cached in PLD, or in the separate directory d for the lam / restarts variants; the key contains seed, model key thk (+ variant suffix), chain state)"""
    d = d or PLD; os.makedirs(d, exist_ok=True); k1 = hashlib.md5(repr((int(inner.seed), inner.thk, inner.xh)).encode()).hexdigest(); f1 = os.path.join(d, f's13_{k1}.npy')
    if os.path.exists(f1):
        try: return np.load(f1)
        except Exception: pass
    picked = inner._stage1(q0, target); np.save(f1 + f'.{os.getpid()}.npy', picked); os.replace(f1 + f'.{os.getpid()}.npy', f1); return picked
# ------------------------------------------------------------------------------------------------ condition table
NAMES_N = ['FS', 'FM', 'FM.k2', 'FM.k3', 'FMs', 'FMs.k2', 'FMs.k3', 'FSpop4', 'FMpop4', 'FSrst4', 'FSx4', 'FMx4', 'FSps2']          # R0-centred (probe of the R0 configuration)
NAMES_L = ['LS', 'LM', 'LSps2', 'R1', 'R1i2.k0', 'R1i2.k2', 'R1i1.k0', 'R1i1.k2']        # learned-centred and R1 (probe of the learned estimator, = the paper's R1 probe)
def cond_table():
    """keys: grp (N | L), center (R0 | L | R1), mem = (kind, arg, kset) | None, own (member-own-best candidates = pool c11), pool_from (score another condition's pool), variant = ('lam', v) | ('rst', v) | ('x4', n_extra_plans) | ('ps', offset)"""
    T = {}
    T['FS'] = dict(grp='N', center='R0', mem=None)
    T['FM'] = dict(grp='N', center='R0', mem=('lap', None, 0), own=True)
    T['FM.k2'] = dict(grp='N', center='R0', mem=('lap', None, 1), pool_from='FM'); T['FM.k3'] = dict(grp='N', center='R0', mem=('lap', None, 2), pool_from='FM')
    T['FSx4'] = dict(grp='N', center='R0', mem=None, variant=('x4', 3)); T['FMx4'] = dict(grp='N', center='R0', mem=('lap', None, 0), pool_from='FSx4')
    for k, ks in (('', 0), ('.k2', 1), ('.k3', 2)): T['FMs' + k] = dict(grp='N', center='R0', mem=('lap', 0.1, ks), pool_from='FM')          # SMALL members (Laplace x0.1: nearly as accurate as the centre, never used to generate a candidate), three independent draws, scoring only
    T['FSpop4'] = dict(grp='N', center='R0', mem=None, variant=('lam', POP_LAM)); T['FMpop4'] = dict(grp='N', center='R0', mem=('lap', None, 0), pool_from='FSpop4')
    T['FSrst4'] = dict(grp='N', center='R0', mem=None, variant=('rst', RST_N)); T['FSps2'] = dict(grp='N', center='R0', mem=None, variant=('ps', PS2))
    T['LS'] = dict(grp='L', center='L', mem=None); T['LM'] = dict(grp='L', center='L', mem=('nets', None, 0), own=True); T['LSps2'] = dict(grp='L', center='L', mem=None, variant=('ps', PS2))
    T['R1'] = dict(grp='L', center='R1', mem=None)
    for k, ks in (('k0', 0), ('k2', 1)): T[f'R1i2.{k}'] = dict(grp='L', center='R1', mem=('iso', 'sigma_C2', ks)); T[f'R1i1.{k}'] = dict(grp='L', center='R1', mem=('iso', 'sigma_C', ks))
    for v in T.values(): v.setdefault('own', False)
    return T
# ------------------------------------------------------------------------------------------------ per-episode machinery
class _Done(Exception): pass
class ProbeU(Probe3):
    forced = None; rec = None; builder = None
    def _swing_start(self, obs):
        taus, Qm, Vm = self.history(); self.pq0 = self.hq0; dur = self.ctx.task_info['duration'] - self.T; target = np.asarray(obs.ref['target'], float); self.q0 = np.asarray(obs.q, float).copy(); n = self.ctx.robot.n
        if self.forced is not None: self.knots = np.asarray(self.forced, float).reshape(4, n); self.plan_info = {}; return
        self.rec = self.builder(self, taus, Qm, Vm, dur, target); raise _Done()
def build_bundle19(P, taus, Qm, Vm, dur, target, names, cfg, cal):
    """Everything that needs the model side for the conditions in `names` (one probe): fit, centres, candidates, instrumented scores. Plain dict. CPU seconds per stage in rec['cpu']."""
    ctx, q0, seed, n = P.ctx, P.q0, int(P.seed), P.ctx.robot.n; cpu = {}; tm = time.process_time; t0 = tm(); key = pkey(P.pq0, taus, Qm)
    T = {k: v for k, v in cond_table().items() if k in names}; sig = dict(sigma_C=cal['sigma_C'], sigma_C2=cal['sigma_C2'])
    cens = {v['center'] for v in T.values()}; CEN = {}; fit = None; NT = None
    if 'R0' in cens: t1 = tm(); fit = ens_fit19(ctx, P.pq0, taus, Qm, Vm, key, cfg); cpu['fit'] = tm() - t1; CEN['R0'] = fit['center']
    if 'L' in cens:
        t1 = tm(); Q0n, V0n, _ = replay3(ctx, np.concatenate([[1.0], np.ones(NL), [1.0, 0.0]]), P.pq0, taus); NT = nets_theta(q0=P.pq0, taus=taus, Qm=Qm, Vm=Vm, Q0n=Q0n, V0n=V0n); cpu['nets'] = tm() - t1; CEN['L'] = NT.mean(0)
    TH = true_theta(seed, 'abc', None)
    if 'R1' in cens: CEN['R1'] = np.asarray(TH, float)
    XC = {k: th2x(v) for k, v in CEN.items()}; zr = np.random.default_rng(int(key[:8], 16) ^ 0x19A); Zi = zr.standard_normal((6, 13))
    def members(c):
        kind, a, ks = c['mem']; xc = XC[c['center']]
        if kind == 'lap': return members_x(xc, (1.0 if a is None else a) * fit['off_all'][3 * ks:3 * ks + 3])
        if kind == 'iso': return members_x(xc, sig[a] * PSD_X * Zi[3 * ks:3 * ks + 3])
        if kind == 'nets': return NT.copy()
    cands = []
    def add(arr):
        arr = np.asarray(arr, float).reshape(4, n)
        for i, c in enumerate(cands):
            if np.abs(c - arr).max() < 1e-12: return i
        cands.append(arr); return len(cands) - 1
    INNER = {}; NE = {}
    def counted(im):
        im.neval = [0]; f = im.sim.run
        def run(q0_, Q, T_, *a, **k): im.neval[0] += len(Q); return f(q0_, Q, T_, *a, **k)
        im.sim.run = run; return im
    def hx(th): return None if th is None else hashlib.md5(np.round(np.asarray(th), 9).tobytes()).hexdigest()
    def inner_of(th, sd=None, thx=None):
        k = (hx(th), sd if sd is not None else seed, hx(thx))
        if k not in INNER:
            _, _, x0 = replay3(ctx, th if thx is None else thx, P.pq0, taus); im = counted(Tuned3SI(ctx, th, x0, dur, P.qp, P.qv)); im.reset(k[1]); INNER[k] = im
        return INNER[k]
    def variant_inner(th, kind, val):
        """a model whose CMA-ES runs with 4x population / 4x restarts; the model key thk carries the setting, so the (lam-blind) pipeline cache key differs from the default one"""
        _, _, x0 = replay3(ctx, th, P.pq0, taus); im = counted(Tuned3SI(ctx, th, x0, dur, P.qp, P.qv)); im.reset(seed)
        im.cfg = dict(im.cfg); im.cfg['lam' if kind == 'lam' else 'restarts'] = val; im.thk = im.thk + f'_{kind}{val}'; return im
    t1 = tm(); C8 = {}
    for cn in sorted(cens): C8[cn] = [add(x.reshape(4, n)) for x in get_picked19(inner_of(CEN[cn]), q0, target)]; NE[f'stage1_{cn}'] = inner_of(CEN[cn]).neval[0]      # CMA-ES rollouts actually run (0 = cache hit)
    cpu['stage1_centres'] = tm() - t1
    SC = {}; sc_time = [0.0]; sc_n = [0]
    def score(spec, ci):
        th, thx = spec; k = (hx(th), hx(thx), ci)
        if k not in SC:
            im = inner_of(th, None, thx); t = tm(); v = im._closed_loop(q0, cands[ci], target); wu, wa, rs, nf = im.last; sc_time[0] += tm() - t; sc_n[0] += 1
            SC[k] = (min(v, 1.0), v, wu, wa, rs, nf)
        return SC[k]
    conds = {}; ctimes = {}
    for name, c in T.items():
        t1 = tm(); cen = CEN[c['center']]; mem = members(c) if c['mem'] is not None else None; v = c.get('variant')
        if c.get('pool_from'): src = conds[c['pool_from']]; pool = list(src['pool']); n8 = src['n8']
        elif v is not None and v[0] in ('lam', 'rst'):
            vdir = os.path.join(PLD, f'var_{v[0]}{v[1]}')      # separate cache directory AND a different model key: the pipeline's cache key does not contain lam / restarts
            vi = variant_inner(cen, v[0], v[1]); pool = [add(x.reshape(4, n)) for x in get_picked19(vi, q0, target, vdir)]; NE[name] = vi.neval[0]
            n8 = len(pool)
        elif v is not None and v[0] == 'x4':                       # the CPU-matched baseline (spike17a's F): 3 further COMPLETE plannings of the same model with other CMA seeds; pool = c8 + their 3 best candidates, centre score only
            pool = list(C8[c['center']]); n8 = len(pool); ne = 0
            for rr in range(v[1]): vi = inner_of(cen, sd=seed + 1000003 * (rr + 1)); pool.append(add(vi.plan(q0, target))); ne += vi.neval[0]
            NE[name] = ne
        elif v is not None and v[0] == 'ps': vi = inner_of(cen, sd=seed + v[1]); pool = [add(vi.plan(q0, target))]; n8 = 1; NE[name] = vi.neval[0]
        else:
            pool = list(C8[c['center']]); n8 = len(pool)
            if c['own']:
                for th in mem: pool.append(add(inner_of(th).plan(q0, target)))
                NE[name + '_members'] = sum(inner_of(th).neval[0] for th in mem)
        tp = tm() - t1; t1 = tm(); s0 = sc_time[0]
        specs = [(cen, None)] + ([(th, None) for th in mem] if mem is not None else [])
        R = [[score(sp, ci) for sp in specs] for ci in pool]; A = lambda i, dt=float: np.array([[x[i] for x in row] for row in R], dt)
        conds[name] = dict(center=c['center'], grp=c['grp'], pool=pool, n8=n8, n_extra=len(pool) - n8, models=np.array([sp[0] for sp in specs]), S=A(0), Sraw=A(1), W=A(2, int), Wall=A(3, int), R=A(4, bool), NF=A(5, bool),
                           mem_kind=None if mem is None else c['mem'][0], kset=0 if mem is None else c['mem'][2], variant=v)
        ctimes[name] = dict(plan=tp, score=tm() - t1, score_new=sc_time[0] - s0)
    # proxy-model (stage-1 simulator) instability flag of each centre's c8 candidates: the planner's own rollout resets (MuJoCo clock jump)
    proxy_bad = {}
    for cn in sorted(cens):
        im = inner_of(CEN[cn]); proxy_bad[cn] = np.array([bool(im.sim.run(q0, cands[ci][None], 1.8)[1][0]) for ci in C8[cn]])
    cpu['conds'] = ctimes; cpu['plan_score_total'] = tm() - t0 - cpu.get('fit', 0.0) - cpu.get('nets', 0.0); cpu['n_scores'] = sc_n[0]; cpu['score_s'] = sc_time[0]
    return dict(key=key, TH=np.asarray(TH, float), cen=CEN, fit_lap_sd=None if fit is None else fit['lap_sd'], fit_cost=None if fit is None else fit['cost'], nets=NT, cands=np.array(cands), C8=C8, conds=conds, proxy_bad=proxy_bad, neval=NE, cpu=cpu)
def _metrics(sc, tr): m = episode_metrics(sc, tr); return dict(success=float(m['success']), min_dist=float(m['min_dist']), inst=int(INST[0]), diverged=float(m['diverged']))
def _inject(seed, attempt):
    """test hook for the exclusion/retry rule: env S19_INJECT_FAIL="seed:times,..." raises RuntimeError in the first `times` attempts of that seed. Inert unless the variable is set."""
    for it in os.environ.get('S19_INJECT_FAIL', '').split(','):
        if it.strip():
            sd, times = it.split(':')
            if int(sd) == int(seed) and attempt < int(times): raise RuntimeError(f'injected failure seed {seed} attempt {attempt}')
def run_seed19(args):
    """(seed, tag) -> episode pickle .scratch/s19/ep/<tag>_<seed>.pkl (resumable: an existing file is returned as is).
    An exception is retried once, then <tag>_<seed>.err.json is written and {'err': True, ...} returned (the driver counts it; the analysis excludes the seed from ALL conditions). A seed with an .err.json is not retried on resume."""
    seed, tag = args; guard19(seed); f = os.path.join(EPD, f'{tag}_{seed}.pkl'); fe = os.path.join(EPD, f'{tag}_{seed}.err.json')
    if os.path.exists(f):
        try: return pickle.load(open(f, 'rb'))
        except Exception: pass
    if os.path.exists(fe): return json.load(open(fe))
    import traceback; t00 = time.process_time(); last = None
    for attempt in (0, 1):
        try: _inject(seed, attempt); return _run_seed19(seed, tag, f)
        except Exception as e: last = dict(err=True, seed=int(seed), attempts=attempt + 1, error=repr(e), traceback=traceback.format_exc()[-3000:], cpu_s=time.process_time() - t00)
    json.dump(last, open(fe + f'.{os.getpid()}.tmp', 'w'), indent=1); os.replace(fe + f'.{os.getpid()}.tmp', fe); return last
def _groups(tag):
    """probe groups: the R0 configuration's probe (T, amp of calib cfg) and the learned estimator's probe (results/spike10b/probe_for_lest.json, also the paper's R1 probe). One group if they coincide."""
    cal = _calib(); cfg = cal['cfg_r0_dt4']; pr = probe_of_lest(); TN, AN = float(cfg['T']), float(cfg['amp'])
    if os.environ.get('S19_TEST_SPLIT') and tag.startswith('smoke'): TN = 0.4                  # test hook (smoke only): forces two different probes to exercise the two-group path
    split = not (abs(TN - float(pr['T'])) < 1e-12 and abs(AN - float(pr['amp'])) < 1e-12)
    return cal, cfg, ([('N', TN, AN, NAMES_N), ('L', float(pr['T']), float(pr['amp']), NAMES_L)] if split else [('NL', float(pr['T']), float(pr['amp']), NAMES_N + NAMES_L)])
def _run_seed19(seed, tag, f):
    t00 = time.process_time(); cal, cfg, groups = _groups(tag); cpu = {}
    t1 = time.process_time(); reset_probe_globals(); m_old = run10((('adapt3', CFG_OLD), seed, None, 'abc', c13.ALLOW)); cpu['fs_old'] = time.process_time() - t1     # the ordinary R0 episode, configuration tuned at dt/2
    parts = []
    for gname, T, ampscale, names in groups:
        amp = np.array([0.5, 0.5, 0.4]) * ampscale
        def builder(P, taus, Qm, Vm, dur, target, names=names): return build_bundle19(P, taus, Qm, Vm, dur, target, names, cfg, cal)
        def go(forced, T=T, amp=amp, builder=builder):
            reset_probe_globals(); INST[0] = 0; sc = scen(seed, 'abc', None); box = {}
            def fac(ctx): p = ProbeU(ctx, None, 'U', T, amp); p.forced = forced; p.builder = builder; box['p'] = p; return p
            try: tr = run_episode(sc, fac, int(seed))
            except _Done: return None, box['p']
            return _metrics(sc, tr), box['p']
        _, p0 = go(None); rec = p0.rec; C = len(rec['cands']); succ = np.full(C, np.nan); dist = np.full(C, np.nan); inst = np.zeros(C, int); et = np.zeros(C); t1 = time.process_time()
        for c in range(C):
            t = time.process_time(); m, _ = go(rec['cands'][c]); succ[c], dist[c], inst[c] = m['success'], m['min_dist'], m['inst']; et[c] = time.process_time() - t
        rec['cpu']['exec'] = time.process_time() - t1; rec.update(succ=succ, dist=dist, inst=inst, exec_cpu=et, probe=dict(T=T, amp=ampscale, group=gname)); parts.append(rec)
    out = merge_parts(parts); out.update(seed=int(seed), fs_old=m_old, cfg_new=cfg, cpu_extra=cpu, split_probe=len(parts) > 1)
    out['cpu']['fs_old'] = cpu['fs_old']; out['cpu']['total'] = time.process_time() - t00
    pickle.dump(out, open(f + f'.{os.getpid()}.tmp', 'wb')); os.replace(f + f'.{os.getpid()}.tmp', f); return out
def merge_parts(parts):
    """concatenate the candidate lists of the probe groups; condition pools / C8 ids are shifted into the global numbering"""
    cands, succ, dist, inst, et, conds, C8, pb, cen, cpuk, off, neval = [], [], [], [], [], {}, {}, {}, {}, {}, 0, {}; grp_of = []
    for p in parts:
        k = len(p['cands']); cands.append(p['cands']); succ.append(p['succ']); dist.append(p['dist']); inst.append(p['inst']); et.append(p['exec_cpu']); grp_of += [p['probe']['group']] * k
        for nm, c in p['conds'].items(): conds[nm] = dict(c, pool=[i + off for i in c['pool']])
        for cn, v in p['C8'].items(): C8[cn] = [i + off for i in v]
        pb.update(p['proxy_bad']); neval.update(p['neval']); cen.update(p['cen']); cpuk[p['probe']['group']] = p['cpu']; off += k
    first = parts[0]; cpu = dict(groups=cpuk, exec=sum(c['exec'] for c in cpuk.values()), fit=sum(c.get('fit', 0.0) for c in cpuk.values()), nets=sum(c.get('nets', 0.0) for c in cpuk.values()),
                                 stage1_centres=sum(c['stage1_centres'] for c in cpuk.values()), plan_score_total=sum(c['plan_score_total'] for c in cpuk.values()), score_s=sum(c['score_s'] for c in cpuk.values()), n_scores=sum(c['n_scores'] for c in cpuk.values()))
    return dict(cands=np.concatenate(cands), succ=np.concatenate(succ), dist=np.concatenate(dist), inst=np.concatenate(inst), exec_cpu=np.concatenate(et), grp_of=grp_of, conds=conds, C8=C8, proxy_bad=pb, neval=neval, cen=cen, TH=first['TH'],
                key=[p['key'] for p in parts], fit_lap_sd=next((p['fit_lap_sd'] for p in parts if p['fit_lap_sd'] is not None), None), fit_cost=next((p['fit_cost'] for p in parts if p['fit_cost'] is not None), None),
                nets=next((p['nets'] for p in parts if p['nets'] is not None), None), probes=[p['probe'] for p in parts], cpu=cpu)
