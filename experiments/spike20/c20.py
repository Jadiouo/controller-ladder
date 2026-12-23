"""spike20 shared code (formal program of the pre-specified rule card v12, not part of this repository; NOT locked until results/spike20/lock.json exists). Question set of the card:
  G   does multi-model scoring (M) still beat the centre model alone (S) when the scoring rollout AND the chain-state replay use the plant step (0.625 ms) and no early stop (mode 'fine')?
  Q1  where does the gain come from?  N+ (centre model, 4 noisy scorings: probe replay AND swing noise), X (centre swing parameters, chain state replayed by the 3 members), P (members' swing parameters, chain state replayed by the centre)
  Q2  H3 - H1 (3 held-out Laplace models vs 1, absolute width b)
  Q3  E = M(F pool) - S(L pool): two pools of 11 candidates (F = FSx4 pool of the fitted centre R0, L = LSx4 pool of the learned centre), scoring never takes part in generating the candidates
Reuses spike19/c19.py by IMPORT (nothing is edited). Modes (scoring rollout / chain-state replay): 'fine' = plant step, no early stop / plant step (primary); 'fcr' = plant step, no early stop / model step 2.5 ms ('fine + coarse replay');
'coarse' = model step 2.5 ms with the 0.04 m early stop / model step (the c19 original; the noise-free default goes through the UNCHANGED c19 closed loop, bit-identical to c19, verify20.py check 1).
SEEDS: default (pilot) mode allows ONLY the already-seen follow-up set 707000-707499. The formal seeds 711000-712999 are allowed ONLY after `enable_formal()`, which verifies the lock file results/spike20/lock.json (card sha256 + hashes of every input file); never before.
OUTPUT: everything under .scratch/s20 (episodes: ep/ or ep_formal/, plan caches: plans/ or plans_formal/). Run with cwd = .scratch/s20/run (MuJoCo writes MUJOCO_LOG.TXT in cwd).
LEAK RULES (checked in verify20.py): scoring noise comes from SeedSequence([seed, 20201, k, which]) (which = 0 swing sensor, 1 swing actuator, 2 probe-replay actuator, 3 probe-replay start q0) with the NOMINAL sensor SD (q 1e-3, qd 1e-2) and the MIDPOINT actuation SD 0.015 Nm, never from the plant streams
[seed,1011] / [seed,1012], never from the episode's drawn act_sigma; the true theta is read ONLY for the true-parameter-centre conditions (T pool), the true plant state ONLY for 'T.Ts' (see `used_true`)."""
import sys, os, json, time, pickle, hashlib, numpy as np, mujoco
H20 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H20, '..'))
sys.path.insert(0, os.path.join(ROOT, 'spike19'))
import c19 as K
from c19 import *                                   # c15c / c10b / c14 names, ens_fit19, nets_theta, th2x, x2th, clipx, members_x, PSD_X, Tuned3SI, ProbeU, UNSTABLE ...
import c19, c15c, c15d, cls15d, c13, c14, c10b, c9b, c10a
from c19 import _Done, _wcount                      # underscore names are not exported by '*'
S20 = os.path.join(ROOT, '.scratch/s20'); EP20 = os.path.join(S20, os.environ.get('S20_EP', 'ep')); PLD20 = os.path.join(S20, os.environ.get('S20_PLANS', 'plans'))
RES20 = os.path.join(ROOT, 'results/spike20'); LOCK20 = os.path.join(RES20, 'lock.json')
for d in (S20, EP20, PLD20): os.makedirs(d, exist_ok=True)
# ------------------------------------------------------------------------------------------------ seeds and guard
SEEN20 = list(range(707000, 707500)); FORMAL20 = list(range(711000, 713000)); SETS20 = dict(seen=SEEN20, smoke=SEEN20[:5], pilot=SEEN20[:100], formal=FORMAL20)
ALLOWED = [(707000, 707499)]                         # the ONLY thing that can be changed is `enable_formal` (lock-checked) or `_init_worker` (inside a worker forked/spawned by a lock-checked parent)
def guard20(seed):
    s = int(seed); assert any(lo <= s <= hi for lo, hi in ALLOWED), f'seed {s} not allowed in spike20 (allowed now: {ALLOWED}; pilot = only the already-seen follow-up set 707000-707499; formal 711000-712999 needs a verified lock; never TEST/TEST-B/C/D/HOLD/CAL/710000+)'
def _apply_allowed():
    c13.ALLOW = tuple(tuple(a) for a in ALLOWED)
def enable_formal(lock_path=None, card_head='## v12'):
    """switch the seed guard to the formal seeds 711000-712999 (and ONLY those). Refuses (SystemExit) unless the lock file exists and every hash in it matches the current files."""
    import lock20
    err = lock20.verify(lock_path or LOCK20, card_head=card_head)
    if err: raise SystemExit('refuse: pre-registration lock check failed:\n' + '\n'.join(err))
    ALLOWED[:] = [(711000, 712999)]; _apply_allowed()
def _init_worker(formal=False):
    if formal: ALLOWED[:] = [(711000, 712999)]; _apply_allowed()
    import warnings; warnings.filterwarnings('ignore')
for _m in (c15c, c15d, cls15d): _m.guard15c = guard20; _m.guard15d = guard20
c13.guard13 = guard20; c14.guard14 = guard20; _apply_allowed()
def _guard10(seeds, allow=()):
    for s in np.atleast_1d(seeds): guard20(s)
c10b.guard = _guard10
# ------------------------------------------------------------------------------------------------ cache redirect: everything that pointed to .scratch/s19/plans now points to PLD20
_CUR = [K.PLD]
def set_plan_dir(d):
    os.makedirs(d, exist_ok=True)
    for _m in list(sys.modules.values()):
        if _m is None: continue
        if getattr(_m, 'PL', None) == _CUR[0]: _m.PL = d
        if getattr(_m, 'PLANS', None) == _CUR[0]: _m.PLANS = d
    K.PLD = d; _CUR[0] = d
set_plan_dir(PLD20)
assert c10b.SUBF == 4 and c10b.PL == PLD20, 'SUBF must be 4 and the plan cache must be redirected'
FINE_DIV = 4                                         # plant step = model step / 4 (spike10b SUBF)
# ------------------------------------------------------------------------------------------------ constants
SIGQ, SIGQD = float(c10a.SIG_Q), float(c10a.SIG_QD)  # nominal sensor SD (1e-3 rad, 1e-2 rad/s): the standard deviations of the plant for cond 'abc' (s = 1), NOT scaled by anything drawn per episode
SIGA_MID = 0.5 * (float(c10a.ACT_LO) + float(c10a.ACT_HI))   # 0.015 Nm: midpoint of the actuation-noise range U(0.01, 0.02); the episode's own value is never read
# width (b): per-coordinate factors x-space [ls, ln m x10, ln d, f] = (mean stored Laplace sd of locked set 2) / (mean stored sd of the confirmation set), 1 / 'lap_sd_per_coord_ratio_conf_over_locked2' of a stored analysis of the Laplace widths (not included)
_RATIO_CONF_OVER_LOCKED2 = [0.7653943901221408, 0.49856057137177956, 0.4265532523332587, 0.42965174788037264, 0.4426497152093438, 0.4488911797029626, 0.44713192594857754, 0.44759589486549467, 0.45184424942851736, 0.4346742768032872, 0.4271540433776871, 0.8574269547203588, 0.9777244034038206]
WIDTH_B = 1.0 / np.array(_RATIO_CONF_OVER_LOCKED2)
# modes: rollout step / early stop / chain-state replay step ('f' fine, 'c' model step)
MODES = dict(fine=dict(fine=True, early=False, st='f'), fcr=dict(fine=True, early=False, st='c'), coarse=dict(fine=False, early=True, st='c'))
MAIN_RULES = ('S', 'M', 'NP', 'X', 'P'); EXTRA_RULES = ('N', 'Xi')           # NP = N+ ; Xi = X_iso (chain state perturbed with the spike17a C1x size); N = swing noise only (descriptive)
# ------------------------------------------------------------------------------------------------ scoring noise streams (independent of the plant streams)
def noise_rngs(seed, k):
    """(swing sensor stream, swing actuator stream) of scoring noise draw k. SeedSequence entropy [seed, 20201, k, 0|1] differs from the plant's [seed, 1011] / [seed, 1012] (arena Real2.reset)."""
    return (np.random.default_rng(np.random.SeedSequence([int(seed), 20201, int(k), 0])), np.random.default_rng(np.random.SeedSequence([int(seed), 20201, int(k), 1])))
def probe_noise(seed, k, n, T, scale=1.0):
    """noise of the probe-segment replay of draw k: actuation (T, n) ~ N(0, SIGA_MID^2) on the commanded torque of every control step (stream 2) and the start q0 error ~ N(0, SIGQ^2) (stream 3).
    Why q0: the plant starts the probe at a true q0 (q_start + U(-0.02, 0.02), arena task reset, qd = 0) and the controller (and so the replay) only sees hq0 = q0_true + sensor noise N(0, SIGQ^2) (first observation, Real2.on_obs); the posterior of the true start is
    hq0 + N(0, SIGQ^2) (the prior width 0.02 >> SIGQ), so adding N(0, SIGQ^2) to hq0 is a draw from what the true start could be. qd0 = 0 exactly in the plant; the replay uses 0, no noise on it. The recorded probe torques are the controller's output
    BEFORE the plant's actuation noise (c10b Probe3.act: taus.append(tau.copy()); noise is added in Real2.on_command), so the replayed chain state misses exactly this noise."""
    rt = np.random.default_rng(np.random.SeedSequence([int(seed), 20201, int(k), 2])); rq = np.random.default_rng(np.random.SeedSequence([int(seed), 20201, int(k), 3]))
    return SIGQ * scale * rq.standard_normal(n), SIGA_MID * scale * rt.standard_normal((T, n))
def plant_rngs(seed): return np.random.default_rng([int(seed), 1011]), np.random.default_rng([int(seed), 1012])
# ------------------------------------------------------------------------------------------------ chain-state replay (coarse = c10b.replay3 itself; fine / noisy = the same loop with the plant step / the noisy torques)
def replay_x0(ctx, th, q0, taus, fine=False, pn=None):
    """state (qpos, qvel) at the end of the probe replayed in the model with parameters th. fine = plant step (model step / 4). pn = (q0 error (n,), torque noise (T, n)) of probe_noise or None.
    pn None and not fine -> c10b.replay3 (unchanged). Order of the noisy torque: controller output (already clipped to +-tau_limit when recorded) + noise, clipped again to +-tau_limit (arena Env.step: on_command, then clip to tau_max)."""
    if pn is None and not fine: return c10b.replay3(ctx, th, q0, taus)[2]
    m = c10b.model_theta(ctx, th)
    if fine: m.opt.timestep = m.opt.timestep / FINE_DIV
    d = mujoco.MjData(m); n = ctx.robot.n; qs = np.asarray(q0, float) + (0.0 if pn is None else pn[0]); d.qpos[:n] = qs; d.qpos[n] = np.pi / 2 - qs.sum(); mujoco.mj_forward(m, d); sub = int(round(ctx.dt / m.opt.timestep))
    for j, tau in enumerate(taus):
        tj = np.asarray(tau, float) if pn is None else np.clip(np.asarray(tau, float) + pn[1][j], -ctx.tau_limit, ctx.tau_limit)
        d.ctrl[:n] = tj
        for _ in range(sub): mujoco.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy()
def replay3_fine(ctx, th, q0, taus):
    """(Q, V, state) at the plant step (kept for verify20 check 2c)"""
    m = c10b.model_theta(ctx, th); m.opt.timestep = m.opt.timestep / FINE_DIV; d = mujoco.MjData(m); n = ctx.robot.n; d.qpos[:n] = q0; d.qpos[n] = np.pi / 2 - q0.sum(); mujoco.mj_forward(m, d)
    sub = int(round(ctx.dt / m.opt.timestep)); Q = np.empty((len(taus), n)); V = np.empty((len(taus), n))
    for j, tau in enumerate(taus):
        d.ctrl[:n] = tau
        for _ in range(sub): mujoco.mj_step(m, d)
        Q[j] = d.qpos[:n]; V[j] = d.qvel[:n]
    return Q, V, (d.qpos.copy(), d.qvel.copy())
# ------------------------------------------------------------------------------------------------ the generalised closed-loop scoring rollout
class Tuned3S20(Tuned3SI):
    """Tuned3SI plus `rollout`: the closed loop of c19.Tuned3SI._closed_loop with options. `_closed_loop` itself is inherited UNCHANGED (the planner's own rescoring in .plan() and every noise-free coarse score use it).
    rollout(q0, Qk, target, fine, early, noise, trace):
      fine   : model integration step / 4 (= the plant step 0.625 ms, 8 sub-steps per control step)
      early  : stop when the closest approach is < r_hit/2 = 0.04 m (the c19 behaviour); False = run the whole 1.9 s
      noise  : None, or dict(sq, sqd, sa, rs, ra): the controller sees q, qd plus N(0, sq^2), N(0, sqd^2) (one draw of n per step, q first then qd, as arena Real2.on_obs), the commanded torque gets N(0, sa^2) added after the
               controller's clip and is clipped again (as arena Env.step); the tip distance is measured on the TRUE model state
    A MuJoCo clock reset returns inf exactly like c19; self.last = (unstable warnings, all warnings, reset, non-finite, closest approach BEFORE a reset)."""
    plan_dt = None
    def rollout(self, q0, Qk, target, fine=False, early=True, noise=None, trace=False):
        ctx, info = self.ctx, self.ctx.task_info; m = ctx.make_model()
        if fine: m.opt.timestep = m.opt.timestep / FINE_DIV
        d = mujoco.MjData(m); n = ctx.robot.n; nf = False
        d.qpos[:] = self.x0[0]; d.qvel[:] = self.x0[1]; mujoco.mj_forward(m, d); sid = m.site('whip_tip').id; arm = self.model; dmin = np.inf
        steps = int(round(info['duration'] / ctx.dt)); t = np.arange(steps) * ctx.dt; qr, qdr, qddr = WT.spline_traj(q0, Qk, t); sub = int(round(ctx.dt / m.opt.timestep)); tr = [] if trace else None
        for k in range(steps):
            q, qd = d.qpos[:n].copy(), d.qvel[:n].copy()
            if noise is not None: q = q + noise['sq'] * noise['rs'].standard_normal(n); qd = qd + noise['sqd'] * noise['rs'].standard_normal(n)
            v = qddr[k] + self.Kp * (qr[k] - q) + self.Kd * (qdr[k] - qd)
            tau = np.clip(arm.inverse(q, qd, v), -ctx.tau_limit, ctx.tau_limit)
            if noise is not None: tau = np.clip(tau + noise['sa'] * noise['ra'].standard_normal(n), -ctx.tau_limit, ctx.tau_limit)
            d.ctrl[:n] = tau; tb = d.time
            for _ in range(sub): mujoco.mj_step(m, d)
            if d.time < tb:
                wu, wa = _wcount(d); self.last = (wu, wa, True, nf, dmin); return float('inf')
            dist = float(np.linalg.norm(d.site_xpos[sid][[0, 2]] - target))
            if not np.isfinite(dist): nf = True
            if trace: tr.append(dist)
            dmin = min(dmin, dist)
            if early and dmin < info['r_hit'] * 0.5: break
        wu, wa = _wcount(d); self.last = (wu, wa, False, nf, dmin)
        if trace: self.trace = np.array(tr)
        return dmin
def get_picked20(inner, q0, target, d=None):
    """stage-1 candidates (cached in PLD20; key = seed, model key thk, chain state) -- same as c19.get_picked19 with the cache in .scratch/s20"""
    d = d or PLD20; os.makedirs(d, exist_ok=True); k1 = hashlib.md5(repr((int(inner.seed), inner.thk, inner.xh)).encode()).hexdigest(); f1 = os.path.join(d, f's13_{k1}.npy')
    if os.path.exists(f1):
        try: return np.load(f1)
        except Exception: pass
    picked = inner._stage1(q0, target); np.save(f1 + f'.{os.getpid()}.npy', picked); os.replace(f1 + f'.{os.getpid()}.npy', f1); return picked
class ProbeU20(ProbeU):
    """c19.ProbeU that also remembers the TRUE plant state at the start of the swing (read only by the condition T.Ts)"""
    env = None; true_state = None
    def _swing_start(self, obs):
        if self.env is not None: self.true_state = (self.env.data.qpos.copy(), self.env.data.qvel.copy())
        super()._swing_start(obs)
# ------------------------------------------------------------------------------------------------ one probe -> every condition
GROUPS_ALL = frozenset({'orig', 'x4', 'main', 'sens', 'extra', 'H', 'tp'})
def build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, opts):
    """opts: dict(groups = subset of GROUPS_ALL (default all), noise_scale = factor on every scoring noise term (tests; 0 = no noise), orig_members = bool (default True: plan the member-own candidates of the original FM / LM; 28 CPU s))
      groups: orig = the original methods FS FM LS LM FSx4 LSx4 (c19 definitions, coarse); x4 = the 3 further complete plannings of both pools (pool c11; needed by every F./L. condition); main = S M NP X P of both pools in mode fine;
              sens = the same five in modes fcr and coarse; extra = N, Xi (fine); H = H1/H3 columns (F pool, fine); tp = true-parameter centre: T.S T.NP T.Xi T.M (small perturbation) T.Ts in fine and T.S|coarse (check_refs)
    Every candidate is later EXECUTED once on the plant (run_seed20). Per condition: pool (global candidate ids), S (clipped min tip distance, lower = better), raw, warning counts, reset / non-finite flags, D (closest approach before a reset)."""
    ctx, q0, seed, n = P.ctx, P.q0, int(P.seed), P.ctx.robot.n; cpu = {}; tm = time.process_time; t0 = tm(); key = pkey(P.pq0, taus, Qm); sig = dict(sigma_C=cal['sigma_C'], sigma_C2=cal['sigma_C2']); used_true = []
    class T:                                         # CPU timer of a named block
        def __init__(s, name): s.name = name
        def __enter__(s): s.t = tm()
        def __exit__(s, *a): cpu[s.name] = cpu.get(s.name, 0.0) + tm() - s.t
    grp = set(opts.get('groups') or GROUPS_ALL); nsc = float(opts.get('noise_scale', 1.0)); orig_members = bool(opts.get('orig_members', True)); assert grp <= GROUPS_ALL, grp - GROUPS_ALL
    pools_on = bool(grp & {'x4', 'main', 'sens', 'extra', 'H'})
    with T('fit'): fit = ens_fit19(ctx, P.pq0, taus, Qm, Vm, key, cfg)
    with T('nets'):
        Q0n, V0n, _ = replay3(ctx, np.concatenate([[1.0], np.ones(NL), [1.0, 0.0]]), P.pq0, taus); NT = nets_theta(q0=P.pq0, taus=taus, Qm=Qm, Vm=Vm, Q0n=Q0n, V0n=V0n)
    CEN = dict(R0=fit['center'], L=NT.mean(0)); TH = None
    if 'tp' in grp:                                  # the ONLY access to the true parameters (centre R1 = the T pool)
        used_true.append('theta'); TH = np.asarray(true_theta(seed, 'abc', None), float); CEN['R1'] = TH
    XC = {k: th2x(v) for k, v in CEN.items()}; zr = np.random.default_rng(int(key[:8], 16) ^ 0x19A); Zi = zr.standard_normal((6, 13)); LAP = fit['off_all']              # same Z as c19 (FM = rows 0-2 of LAP)
    MEM = dict(lap3=members_x(XC['R0'], 1.0 * LAP[0:3]), nets=NT.copy(), lap9b=members_x(XC['R0'], LAP * WIDTH_B[None, :]),
               chainF=members_x(XC['R0'], sig['sigma_C'] * PSD_X * Zi[0:3]), chainL=members_x(XC['L'], sig['sigma_C'] * PSD_X * Zi[0:3]))      # chainF / chainL: the chain-state perturbation size of spike17a C1x (X_iso)
    if 'tp' in grp: MEM['iso_T'] = members_x(XC['R1'], sig['sigma_C'] * PSD_X * Zi[0:3])      # spike17a D1 around the true parameters
    if opts.get('members_eq_centre'):                 # TEST HOOK (verify20 check 2): every member = its centre, so M / X / P columns must equal the S column bitwise
        for k_, c_ in (('lap3', 'R0'), ('nets', 'L'), ('chainF', 'R0'), ('chainL', 'L')): MEM[k_] = np.stack([CEN[c_]] * 3)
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
    def inner_of(th, sd=None, thx=None, st='c', pn=None):
        """model with swing parameters th; chain state replayed with thx (default th) at the model step ('c') or the plant step ('f'), pn = probe-noise draw index or None, or the TRUE plant state ('T', condition T.Ts only)"""
        k = (hx(th), sd if sd is not None else seed, hx(thx), st, pn)
        if k not in INNER:
            if st == 'T': assert P.true_state is not None and pn is None; used_true.append('state'); x0 = (np.array(P.true_state[0], float), np.array(P.true_state[1], float))
            else: x0 = replay_x0(ctx, th if thx is None else thx, P.pq0, taus, fine=(st == 'f'), pn=None if pn is None else probe_noise(seed, pn, n, len(taus), nsc))
            im = counted(Tuned3S20(ctx, th, x0, dur, P.qp, P.qv)); im.reset(k[1]); INNER[k] = im
        return INNER[k]
    # ---- stage 1 of the centres (cached), candidate pools c8
    with T('stage1_centres'):
        C8 = {}
        for cn in ('R0', 'L') + (('R1',) if 'tp' in grp else ()): C8[cn] = [add(x.reshape(4, n)) for x in get_picked20(inner_of(CEN[cn]), q0, target)]; NE[f'stage1_{cn}'] = inner_of(CEN[cn]).neval[0]
    POOL = {cn: list(v) for cn, v in C8.items()}
    # ---- member-own-best candidates (pool c11 of the ORIGINAL FM and LM) and the 3 further complete plannings (FSx4, LSx4 = the F and L pools)
    PM_R0, PM_L = [], []
    if 'orig' in grp and orig_members:
        with T('plan_members_R0'): PM_R0 = [add(inner_of(th).plan(q0, target)) for th in MEM['lap3']]
        NE['FM_members'] = sum(inner_of(th).neval[0] for th in MEM['lap3'])
        with T('plan_members_L'): PM_L = [add(inner_of(th).plan(q0, target)) for th in MEM['nets']]
        NE['LM_members'] = sum(inner_of(th).neval[0] for th in MEM['nets'])
    X4 = {}
    if grp & {'orig', 'x4', 'main', 'sens', 'extra', 'H'}:
        for cn in ('R0', 'L'):
            with T(f'plan_x4_{cn}'):
                X4[cn] = []; ne = 0
                for rr in range(3): vi = inner_of(CEN[cn], sd=seed + 1000003 * (rr + 1)); X4[cn].append(add(vi.plan(q0, target))); ne += vi.neval[0]
            NE[f'x4_{cn}'] = ne
    # ---- scoring machinery. spec = (swing parameters, chain-state parameters or None, replay kind 'f'|'c'|'T', swing-noise draw or None, probe-noise draw or None)
    SC = {}; stat = dict(n=0, s={})
    def score(spec, ci, mode):
        th, thx, st, nk, pn = spec; k = (hx(th), hx(thx), st, nk, pn, ci, mode)
        if k not in SC:
            im = inner_of(th, None, thx, st, pn); t = tm(); md = MODES[mode]
            if mode == 'coarse' and nk is None: v = im._closed_loop(q0, cands[ci], target); wu, wa, rs, nf = im.last; dp = v
            else:
                nz = None
                if nk is not None: rs_, ra_ = noise_rngs(seed, nk); nz = dict(sq=SIGQ * nsc, sqd=SIGQD * nsc, sa=SIGA_MID * nsc, rs=rs_, ra=ra_)
                v = im.rollout(q0, cands[ci], target, fine=md['fine'], early=md['early'], noise=nz); wu, wa, rs, nf, dp = im.last
            stat['n'] += 1; stat['s'][mode] = stat['s'].get(mode, 0.0) + tm() - t
            SC[k] = (min(v, 1.0), v, wu, wa, rs, nf, dp)
        return SC[k]
    conds = {}; ctimes = {}
    def cond(name, pool, specs, mode, n8=None):
        t1 = tm(); R = [[score(sp, ci, mode) for sp in specs] for ci in pool]; A = lambda i, dt=float: np.array([[x[i] for x in row] for row in R], dt)
        conds[name] = dict(pool=list(pool), n8=len(pool) if n8 is None else n8, S=A(0), Sraw=A(1), W=A(2, int), Wall=A(3, int), R=A(4, bool), NF=A(5, bool), D=A(6), models=np.array([sp[0] for sp in specs]), mode=mode,
                           spec_desc=[f'{st}|nk={nk}|pn={pn}|thx={"-" if thx is None else hx(thx)[:6]}' for th, thx, st, nk, pn in specs])
        ctimes[name] = ctimes.get(name, 0.0) + tm() - t1
    def sp(th, mode, thx=None, nk=None, pn=None): return (th, thx, MODES[mode]['st'], nk, pn)
    def rule_specs(rule, c, mem, chain, mode):
        if rule == 'S': return [sp(c, mode)]
        if rule == 'M': return [sp(c, mode)] + [sp(m, mode) for m in mem]
        if rule == 'NP': return [sp(c, mode, None, k, k) for k in range(4)]
        if rule == 'N': return [sp(c, mode, None, k, None) for k in range(4)]
        if rule == 'X': return [sp(c, mode)] + [sp(c, mode, m) for m in mem]
        if rule == 'P': return [sp(c, mode)] + [sp(m, mode, c) for m in mem]
        if rule == 'Xi': return [sp(c, mode)] + [sp(c, mode, t) for t in chain]
        raise ValueError(rule)
    cR0, cL, cR1 = CEN['R0'], CEN['L'], CEN.get('R1'); Ffull = POOL['R0'] + X4.get('R0', []); Lfull = POOL['L'] + X4.get('L', [])
    # ---- block 'orig': the conditions of c19 (bit-identical to c19; verify20 check 1) and LSx4
    if 'orig' in grp:
        cond('FS', POOL['R0'], [sp(cR0, 'coarse')], 'coarse', 8); cond('LS', POOL['L'], [sp(cL, 'coarse')], 'coarse', 8); cond('FSx4', Ffull, [sp(cR0, 'coarse')], 'coarse', 8); cond('LSx4', Lfull, [sp(cL, 'coarse')], 'coarse', 8)
        if orig_members:
            cond('FM', POOL['R0'] + PM_R0, [sp(cR0, 'coarse')] + [sp(t, 'coarse') for t in MEM['lap3']], 'coarse', 8); cond('LM', POOL['L'] + PM_L, [sp(cL, 'coarse')] + [sp(t, 'coarse') for t in MEM['nets']], 'coarse', 8)
    # ---- the two pools (11 candidates each): five main rules in fine (G, Q1, Q3) and in the sensitivity modes, extra rules in fine
    PO = dict(F=dict(ids=Ffull, c=cR0, mem=MEM['lap3'], chain=MEM['chainF']), L=dict(ids=Lfull, c=cL, mem=MEM['nets'], chain=MEM['chainL']))
    for pn_, pd in PO.items():
        if not (grp & {'main', 'sens', 'extra'}): break
        modes = (['fine'] if 'main' in grp else []) + (['fcr', 'coarse'] if 'sens' in grp else [])
        for mode in modes:
            for rule in MAIN_RULES: cond(f'{pn_}.{rule}|{mode}', pd['ids'], rule_specs(rule, pd['c'], pd['mem'], pd['chain'], mode), mode)
        if 'extra' in grp:
            for rule in EXTRA_RULES: cond(f'{pn_}.{rule}|fine', pd['ids'], rule_specs(rule, pd['c'], pd['mem'], pd['chain'], 'fine'), 'fine')
    if 'H' in grp: cond('F.H|fine', Ffull, [sp(t, 'fine') for t in MEM['lap9b']], 'fine')            # H1 = mean over the 9 columns of the single-model pick, H3 = mean over 3 groups of 3 columns of the hit06 pick
    # ---- true-parameter centre (T pool: the 8 stage-1 candidates of R1), descriptive; the only conditions that read the true parameters (T.Ts also the true plant state)
    if 'tp' in grp:
        cond('T.S|coarse', POOL['R1'], [sp(cR1, 'coarse')], 'coarse'); cond('T.S|fine', POOL['R1'], [sp(cR1, 'fine')], 'fine'); cond('T.NP|fine', POOL['R1'], rule_specs('NP', cR1, None, None, 'fine'), 'fine')
        cond('T.Xi|fine', POOL['R1'], rule_specs('Xi', cR1, None, MEM['iso_T'], 'fine'), 'fine'); cond('T.M|fine', POOL['R1'], rule_specs('M', cR1, MEM['iso_T'], None, 'fine'), 'fine')      # T.M = small perturbation of all parameters
        if P.true_state is not None: cond('T.Ts|fine', POOL['R1'], [(cR1, None, 'T', None, None)], 'fine')
    cpu['score_by_mode'] = dict(stat['s']); cpu['n_scores'] = stat['n']; cpu['conds'] = ctimes; cpu['plan_score_total'] = tm() - t0 - cpu.get('fit', 0.0) - cpu.get('nets', 0.0)
    return dict(key=key, TH=TH, cen=CEN, fit_lap_sd=fit['lap_sd'], fit_cost=fit['cost'], nets=NT, cands=np.array(cands), C8=C8, PM=dict(R0=PM_R0, L=PM_L), X4=X4, conds=conds, neval=NE, cpu=cpu, used_true=list(used_true),
                mem={k: np.asarray(v) for k, v in MEM.items()}, pools=dict(F=Ffull, L=Lfull, T=POOL.get('R1')))
# ------------------------------------------------------------------------------------------------ episodes
def _metrics(sc, tr): m = episode_metrics(sc, tr); return dict(success=float(m['success']), min_dist=float(m['min_dist']), inst=int(INST[0]), diverged=float(m['diverged']))
def _inject(seed, attempt):
    for it in os.environ.get('S20_INJECT_FAIL', '').split(','):
        if it.strip():
            sd, times = it.split(':')
            if int(sd) == int(seed) and attempt < int(times): raise RuntimeError(f'injected failure seed {seed} attempt {attempt}')
def make_go(seed, builder, cond='abc'):
    cal = K._calib(); cfg = cal['cfg_r0_dt4']; pr = probe_of_lest(); TN, AN = float(cfg['T']), float(cfg['amp'])
    assert abs(TN - float(pr['T'])) < 1e-12 and abs(AN - float(pr['amp'])) < 1e-12, 'R0 probe differs from the learned estimator probe (one probe group only)'
    amp = np.array([0.5, 0.5, 0.4]) * AN
    def go(forced, cond=cond):
        reset_probe_globals(); INST[0] = 0; sc = scen(seed, cond, None); env = sc.make_env(); box = {}
        def fac(ctx): p = ProbeU20(ctx, None, 'U', TN, amp); p.forced = forced; p.builder = builder; p.env = env; box['p'] = p; return p
        try: tr = run_episode(sc, fac, int(seed), env=env)
        except _Done: return None, box['p'], None
        return _metrics(sc, tr), box['p'], tr
    return go, cal, cfg, AN
def run_seed20(args):
    """(seed, tag[, opts]) -> EP20/<tag>_<seed>.pkl (resumable; an existing pickle is returned; one retry, then <tag>_<seed>.err.json)"""
    seed, tag = args[:2]; opts = args[2] if len(args) > 2 else {}; guard20(seed); f = os.path.join(EP20, f'{tag}_{seed}.pkl'); fe = os.path.join(EP20, f'{tag}_{seed}.err.json')
    if os.path.exists(f):
        try: return pickle.load(open(f, 'rb'))
        except Exception: pass
    if os.path.exists(fe): return json.load(open(fe))
    import traceback; t00 = time.process_time(); last = None
    for attempt in (0, 1):
        try: _inject(seed, attempt); return _run_seed20(seed, tag, f, opts)
        except Exception as e: last = dict(err=True, seed=int(seed), attempts=attempt + 1, error=repr(e), traceback=traceback.format_exc()[-3000:], cpu_s=time.process_time() - t00)
    json.dump(last, open(fe + f'.{os.getpid()}.tmp', 'w'), indent=1); os.replace(fe + f'.{os.getpid()}.tmp', fe); return last
def _run_seed20(seed, tag, f, opts):
    t00 = time.process_time(); cal = K._calib(); cfg = cal['cfg_r0_dt4']
    def builder(P, taus, Qm, Vm, dur, target): return build_bundle20(P, taus, Qm, Vm, dur, target, cfg, cal, opts)
    go, _, _, ampscale = make_go(seed, builder); _, p0, _ = go(None); rec = p0.rec; C = len(rec['cands']); succ = np.full(C, np.nan); dist = np.full(C, np.nan); inst = np.zeros(C, int); et = np.zeros(C); t1 = time.process_time()
    for c in range(C):
        t = time.process_time(); m, _, _ = go(rec['cands'][c]); succ[c], dist[c], inst[c] = m['success'], m['min_dist'], m['inst']; et[c] = time.process_time() - t
    rec['cpu']['exec'] = time.process_time() - t1; rec['cpu']['total'] = time.process_time() - t00
    out = dict(rec, succ=succ, dist=dist, inst=inst, exec_cpu=et, seed=int(seed), cfg=cfg, opts=opts)
    pickle.dump(out, open(f + f'.{os.getpid()}.tmp', 'wb')); os.replace(f + f'.{os.getpid()}.tmp', f); return out
