"""spike17a shared code: why does multi-model scoring (robust plan selection) help on the whip, and does it depend on the size of the parameter uncertainty?
Reuses spike15c/15d code unchanged (ProbeB design, cls15d.ens_fit logic, the frozen L-dec4 nets). Nothing is changed in any existing spike.

One worker call = ONE seed = every condition of the experiment on the SAME episode, so all comparisons are paired:
  * one probe (open loop, seed-deterministic), then at the start of the swing three CENTRES: R0 (T-adapt3-full fit, classical), L (mean theta of the 3 frozen L-dec4 nets), R1 (true theta);
  * for each centre the 8 stage-1 candidates (pool c8); for chosen conditions also the "own-best" candidate of each member (pool c11) or of 3 extra CMA restarts at the centre theta (condition F);
  * every candidate is scored in the closed-loop model of the centre and of the condition's members (each with its own replayed chain state) -> S;
  * every candidate is EXECUTED on the true plant (the controlled body) once; so any selection rule is evaluated offline on real executions.
Pool c8 = the 8 stage-1 candidates of the centre (scoring effect only); pool c11 = c8 + 3 member-own-best candidates (formal run: only Bw1, Lb, C1, D1; F: 3 restart candidates).
Conditions (names used everywhere):  A (R0, centre-only scoring) | Bw0.1 .. Bw2 (R0 centre + Laplace members at width x w) | C1 (R0 + isotropic members, size of the learned spread) | C2 (R0 + isotropic, size of the Laplace w=1 spread)
  | D1, D2 (R1 true theta + isotropic members of sizes C1, C2) | Lb (learned centre + the 3 nets = the B members, selected with hit06) | E1 (learned centre + Laplace w=1 OFFSETS) | E2 (R0 centre + the nets' OFFSETS) | F (R0, 3 extra CMA restarts, centre-only scoring; equal compute).
Further conditions: Fm (pool c8 + F's 3 restart candidates, scored in Bw1's centre + 3 Laplace members), '<name>.k2' (a second independent member draw for Bw0.1..Bw2, C1, D1; c8 only),
  Bw0.01 / Bw0.001 and C1th / C1x / D1th / D1x (only theta / only the chain state perturbed), execution of the c8 candidates of R0 and R1 under 2 extra noise streams (STREAM_REPS), and the retry/exclusion rule of run_seed17.
Seeds: only CAL 1000-1049 / 2000-2149 (smoke) and the fresh block NEW17 (707000-707499). Never TEST 0-49 / TEST-B / TEST-C / TEST-D, never HOLD.
Plan caches are redirected to .scratch/s17a/plans (no other spike's cache is written). Run with cwd = .scratch/s17a/run (MuJoCo writes MUJOCO_LOG.TXT in cwd)."""
import sys, os, json, time, pickle, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
for d in ('spike15d', 'spike15c'): sys.path.insert(0, os.path.join(ROOT, d))
import c15d, c15c, cls15d, c13, c14, c10b
from c15c import *                                  # r10b/c10b/c14 names: Probe3, Tuned3S, replay3, scen, pkey, run_episode, episode_metrics, INST, probe_of_lest, reset_probe_globals, ...
from scipy.optimize import least_squares
S17 = os.path.join(ROOT, '.scratch/s17a'); RES17 = os.path.join(ROOT, 'results/spike17a'); EPD = os.path.join(S17, 'ep'); PLD = os.path.join(S17, os.environ.get('S17_PLANS', 'plans'))
for d in (S17, RES17, EPD, PLD): os.makedirs(d, exist_ok=True)
# ------------------------------------------------------------------------------------------------ seeds and guard
CAL17 = list(range(1000, 1050)) + list(range(2000, 2150)); NEW17 = list(range(707000, 707500))
SETS17 = dict(cal=CAL17, smoke=CAL17[:5], new=NEW17)
def guard17(seed):
    s = int(seed); ok = (1000 <= s < 1050) or (2000 <= s < 2150) or (707000 <= s <= 707499)
    assert ok, f'seed {s} not allowed in spike17a (CAL for smoke, 707000-707499 for the experiment; never TEST 0-49 / TEST-B / TEST-C / TEST-D / HOLD)'
for _m in (c15c, c15d, cls15d): _m.guard15c = guard17; _m.guard15d = guard17
c13.guard13 = guard17; c14.guard14 = guard17; c13.ALLOW = ((707000, 707499),)
# ------------------------------------------------------------------------------------------------ cache redirect (writes only under .scratch/s17a)
for _m in list(sys.modules.values()):
    if _m is not None and getattr(_m, 'PL', None) == c10b.PL: _m.PL = PLD
import c9b
for _m in list(sys.modules.values()):
    if _m is not None and getattr(_m, 'PLANS', None) == getattr(c9b, 'PLANS', object()): _m.PLANS = PLD
# ------------------------------------------------------------------------------------------------ constants fixed in the v10 card
WIDTHS = (0.1, 0.25, 0.5, 1.0, 2.0)
WIDTHS_LOW = (0.01, 0.001)                           # descriptive only (not in the fit of H17a)
K2_BASE = ('Bw0.1', 'Bw0.25', 'Bw0.5', 'Bw1', 'Bw2', 'C1', 'D1')       # K=2 member draws (second draw = condition name + '.k2'; c8 only)
STREAM_REPS = (7001, 7002)                           # two extra execution-noise streams for the c8 candidates of R0 and R1 (plant parameters unchanged)
CAL_JSON = os.path.join(RES17, 'calib.json')
def _calib(): return json.load(open(CAL_JSON))
PSD_X = cls15d.PSD_X                                # generative prior sd in x-space (spike15d constants)
LOX, HIX, XS = pm_spec('full')
def th2x(th): th = np.asarray(th, float); return np.concatenate([th[:1], np.log(th[1:11]), [np.log(th[11])], [th[12] * 1e3]])
def x2th(x): return unpack('full', np.asarray(x, float))
def clipx(x): return np.clip(x, LOX + 1e-9, HIX - 1e-9)
def members_x(xc, offs): return np.stack([x2th(clipx(xc + o)) for o in offs])          # (3,13) theta
# ------------------------------------------------------------------------------------------------ R0 fit + Laplace (copy of cls15d.ens_fit, MS parts dropped; additionally returns xc and the raw offsets Z L^T)
def ens_fit17(ctx, q0, taus, Qm, Vm, key):
    cfg = cls15d.CFG; pm = 'full'; lo, hi, xs = pm_spec(pm); sq, sv = cfg['sq'], cfg['sv']; preg = cfg['preg']; n = len(taus)
    def res_T(x, T):
        try: Q, V, _ = replay3(ctx, unpack(pm, x), q0, taus[:T])
        except Exception: return np.full(T * 6 + NL + 1, 1e3)
        r = [((Q - Qm[:T]) / sq).ravel(), ((V - Vm[:T]) / sv).ravel(), preg * (x[1:11] - x[1:11].mean()) / 0.3, np.array([(x[12] - 2.0) / cfg['fr_sd']])]
        return np.nan_to_num(np.concatenate(r), nan=1e3, posinf=1e3, neginf=-1e3).clip(-1e3, 1e3)
    Ts = [max(5, int(round(f * n))) for f in cfg['prefixes']]; ng = cfg['ngrid']
    g = [np.linspace(BOX['ls'][0], BOX['ls'][1], ng), np.linspace(-1.2, 1.2, ng), np.linspace(-2.0, 2.0, ng)]
    pts = [np.array([a] + [b] * NL + [c, 2.0]) for a in g[0] for b in g[1] for c in g[2]]
    cs = np.array([0.5 * (res_T(p, Ts[0]) ** 2).sum() for p in pts]); order = np.argsort(cs)
    rng = np.random.default_rng(int(key[:8], 16)); starts = [pts[j] for j in order[:8]]
    for _ in range(4): starts.append(np.concatenate([[rng.uniform(.8, 1.2)], rng.uniform(-1, 1) + rng.uniform(-.3, .3, NL), [rng.uniform(-2, 2), rng.uniform(1, 3)]]))
    X, C, J = [], [], []
    for x in starts:
        for T in Ts:
            r = least_squares(res_T, np.clip(x, lo + 1e-9, hi - 1e-9), args=(T,), bounds=(lo, hi), x_scale=xs, diff_step=1e-3, max_nfev=cfg.get('nfev', 30), loss=cfg['loss'], f_scale=cfg.get('f_scale', 1.0)); x = r.x
        X.append(r.x); C.append(r.cost); J.append(r.jac)
    X = np.array(X); C = np.array(C); ib = int(np.argmin(C[:4])); xc = X[ib]
    Jb = J[ib]; Hh = Jb.T @ Jb + np.diag(1.0 / cls15d.PSD_X ** 2); Sig = np.linalg.inv(Hh); Sig = 0.5 * (Sig + Sig.T); L = np.linalg.cholesky(Sig + 1e-12 * np.eye(13))
    r2 = np.random.default_rng(int(key[8:16], 16)); Z = r2.standard_normal((9, 13)); OFF = Z @ L.T; XL = np.clip(xc + OFF, lo + 1e-9, hi - 1e-9); lap = np.array([unpack(pm, x) for x in XL])
    return dict(center=unpack(pm, xc), xc=xc, off=OFF[:3], off_all=OFF, lap=lap, lap_sd=np.sqrt(np.diag(Sig)), ib=ib, cost=float(C[ib]))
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
# ------------------------------------------------------------------------------------------------ condition table
# name -> dict(center in {R0,L,R1}, members: kind, own: pool c11 candidates (member-own-best) generated?, restart: F)
def cond_table(own):
    """own = set of condition names for which the member-own-best candidates (pool c11) are generated. Everything else is pool c8 only.
    Keys of a condition: center, mem=(kind, a) or None, kset (which draw of members, 0 or 1), split (None | 'th' | 'x': perturb only theta / only the chain state), pool_from (borrow the extra candidates of another condition)."""
    T = {}
    T['A'] = dict(center='R0', mem=None)
    for w in WIDTHS + WIDTHS_LOW: T[f'Bw{w:g}'] = dict(center='R0', mem=('lap', w))
    T['C1'] = dict(center='R0', mem=('iso', 'sigma_C')); T['C2'] = dict(center='R0', mem=('iso', 'sigma_C2'))
    T['D1'] = dict(center='R1', mem=('iso', 'sigma_C')); T['D2'] = dict(center='R1', mem=('iso', 'sigma_C2')); T['R1'] = dict(center='R1', mem=None)
    T['Lb'] = dict(center='L', mem=('nets', None)); T['L0'] = dict(center='L', mem=None)
    T['E1'] = dict(center='L', mem=('lapoff', 1.0)); T['E2'] = dict(center='R0', mem=('netoff', None))
    T['F'] = dict(center='R0', mem=('restart', 3))
    T['Fm'] = dict(center='R0', mem=('lap', 1.0), pool_from='F')           # pool c8 + F's 3 restart candidates, scored in Bw1's centre + 3 Laplace members (same models as Bw1), so Bw1(c11) - Fm differs only in the candidate source
    for k in K2_BASE: T[k + '.k2'] = dict(T[k], kset=1)                     # second member draw
    T['C1th'] = dict(T['C1'], split='th'); T['C1x'] = dict(T['C1'], split='x'); T['D1th'] = dict(T['D1'], split='th'); T['D1x'] = dict(T['D1'], split='x')   # theta-only / chain-state-only
    for k, v in T.items(): v['own'] = (k in own) or v['mem'] is not None and v['mem'][0] == 'restart'; v.setdefault('kset', 0); v.setdefault('split', None)
    return T
OWN_ALL = {'Bw0.1', 'Bw0.25', 'Bw0.5', 'Bw1', 'Bw2', 'C1', 'C2', 'D1', 'D2', 'Lb', 'E1', 'E2'}
OWN_CORE = {'Bw1', 'Lb', 'C1', 'D1'}               # the conditions that also get member-own-best candidates (pool c11) in the formal run; F always has its 3 CMA restarts. OWN_ALL (smoke / budget measurement only) = every member condition
# ------------------------------------------------------------------------------------------------ per-episode machinery
class _Done(Exception): pass
SPEC = {'own': OWN_CORE, 'restart_seed': 1000003}
class ProbeU(Probe3):
    forced = None; rec = None
    def _swing_start(self, obs):
        taus, Qm, Vm = self.history(); self.pq0 = self.hq0; dur = self.ctx.task_info['duration'] - self.T; target = np.asarray(obs.ref['target'], float); self.q0 = np.asarray(obs.q, float).copy(); n = self.ctx.robot.n
        if self.forced is not None: self.knots = np.asarray(self.forced, float).reshape(4, n); self.plan_info = {}; return
        self.rec = build_bundle(self, taus, Qm, Vm, dur, target); raise _Done()
def get_picked17(inner, q0, target):
    n = inner.ctx.robot.n; k1 = hashlib.md5(repr((int(inner.seed), inner.thk, inner.xh)).encode()).hexdigest(); f1 = os.path.join(PLD, f's13_{k1}.npy')
    if os.path.exists(f1):
        try: return np.load(f1)
        except Exception: pass
    picked = inner._stage1(q0, target); np.save(f1 + f'.{os.getpid()}.npy', picked); os.replace(f1 + f'.{os.getpid()}.npy', f1); return picked
def build_bundle(P, taus, Qm, Vm, dur, target):
    """Everything that needs the model side: fits, centres, candidates, scores. Returns a plain dict (picklable). CPU seconds per stage in rec['cpu']."""
    ctx, q0, seed, n = P.ctx, P.q0, int(P.seed), P.ctx.robot.n; cpu = {}; tm = lambda: time.process_time(); t0 = tm(); key = pkey(P.pq0, taus, Qm)
    Q0n, V0n, _ = replay3(ctx, np.concatenate([[1.0], np.ones(NL), [1.0, 0.0]]), P.pq0, taus)
    own = SPEC['own']; T = cond_table(own); cal = _calib(); sig = dict(sigma_C=cal['sigma_C'], sigma_C2=cal['sigma_C2'])
    t1 = tm(); fit = ens_fit17(ctx, P.pq0, taus, Qm, Vm, key); cpu['fit'] = tm() - t1
    t1 = tm(); NT = nets_theta(P.pq0, taus, Qm, Vm, Q0n, V0n); cpu['nets'] = tm() - t1
    TH = true_theta(seed, 'abc', None); thR0 = fit['center']; thL = NT.mean(0); xR0 = th2x(thR0); xL = th2x(thL); xR1 = th2x(TH)
    CEN = dict(R0=thR0, L=thL, R1=np.asarray(TH, float)); XC = dict(R0=xR0, L=xL, R1=xR1)
    zr = np.random.default_rng(int(key[:8], 16) ^ 0x17A); Zi = zr.standard_normal((6, 13)); lapoff = fit['off']; lapoffs = fit['off_all']; netoff = th2x_rows(NT) - xL
    def members(c):
        kind, a = c['mem']; xc = XC[c['center']]; k3 = 3 * c.get('kset', 0)
        if kind == 'lap': return members_x(xc, a * lapoffs[k3:k3 + 3])
        if kind == 'iso': return members_x(xc, sig[a] * PSD_X * Zi[k3:k3 + 3])
        if kind == 'nets': return NT.copy()
        if kind == 'lapoff': return members_x(xc, a * lapoff)
        if kind == 'netoff': return members_x(xc, netoff)
        return None
    cands = []; ctimes = {}
    def add(arr):
        arr = np.asarray(arr, float).reshape(4, n)
        for i, c in enumerate(cands):
            if np.abs(c - arr).max() < 1e-12: return i
        cands.append(arr); return len(cands) - 1
    INNER = {}
    def hx(th): return None if th is None else hashlib.md5(np.round(np.asarray(th), 9).tobytes()).hexdigest()
    def inner_of(th, sd=None, thx=None):
        """model with parameters th; its chain state is replayed with thx (default th). The cache key contains both."""
        k = (hx(th), sd if sd is not None else seed, hx(thx))
        if k not in INNER:
            _, _, x0 = replay3(ctx, th if thx is None else thx, P.pq0, taus); im = Tuned3S(ctx, th, x0, dur, P.qp, P.qv); im.reset(k[1]); INNER[k] = im
        return INNER[k]
    t1 = tm(); C8 = {}
    for cn in ('R0', 'L', 'R1'): C8[cn] = [add(x.reshape(4, n)) for x in get_picked17(inner_of(CEN[cn]), q0, target)]
    cpu['stage1_centres'] = tm() - t1
    SC = {}; sc_time = [0.0]
    def score(spec, ci):
        th, thx = spec; k = (hx(th), hx(thx), ci)
        if k not in SC:
            t = tm(); SC[k] = min(inner_of(th, None, thx)._closed_loop(q0, cands[ci], target), 1.0); sc_time[0] += tm() - t
        return SC[k]
    conds = {}
    for name, c in T.items():
        t1 = tm(); cen = CEN[c['center']]; mem = members(c) if c['mem'] is not None and c['mem'][0] != 'restart' else None; pool = list(C8[c['center']]); extra = []
        if c.get('pool_from'): extra = list(conds[c['pool_from']]['pool'][len(C8[c['center']]):])      # the very same extra candidates as the source condition
        elif c['own']:
            if c['mem'][0] == 'restart':
                for r in range(c['mem'][1]): extra.append(add(inner_of(cen, seed + SPEC['restart_seed'] * (r + 1)).plan(q0, target)))
            else:
                for th in mem: extra.append(add(inner_of(th).plan(q0, target)))
        pool = pool + extra; tp = tm() - t1; t1 = tm(); s0 = sc_time[0]
        if mem is None: specs = [(cen, None)]
        elif c['split'] == 'th': specs = [(cen, None)] + [(th, cen) for th in mem]            # member theta, chain state of the centre
        elif c['split'] == 'x': specs = [(cen, None)] + [(cen, th) for th in mem]             # centre theta, chain state replayed with the member theta
        else: specs = [(cen, None)] + [(th, None) for th in mem]
        S = np.array([[score(sp, ci) for sp in specs] for ci in pool])
        conds[name] = dict(center=c['center'], pool=pool, n_extra=len(extra), models=np.array([sp[0] for sp in specs]), models_x=np.array([sp[0] if sp[1] is None else sp[1] for sp in specs]), S=S, mem_kind=None if c['mem'] is None else c['mem'][0], kset=c['kset'], split=c['split']); ctimes[name] = dict(plan=tp, score=tm() - t1, score_new=sc_time[0] - s0)
    cpu['conds'] = ctimes; cpu['plan_score_total'] = tm() - t0 - cpu['fit'] - cpu['nets']
    return dict(key=key, TH=np.asarray(TH, float), cen=CEN, fit_lap_sd=fit['lap_sd'], fit_cost=fit['cost'], lap_w1=fit['lap'][:3], nets=NT, cands=np.array(cands), C8=C8, conds=conds, cpu=cpu, own=sorted(own))
def th2x_rows(TH): return np.stack([th2x(t) for t in TH])
def _metrics(sc, tr): m = episode_metrics(sc, tr); return dict(success=float(m['success']), min_dist=float(m['min_dist']), inst=int(INST[0]), diverged=float(m['diverged']))
def _inject(seed, attempt):
    """test hook for the exclusion/retry rule: env S17_INJECT_FAIL="seed:times,seed:times" raises RuntimeError in the first `times` attempts of that seed. Inert unless the variable is set."""
    for it in os.environ.get('S17_INJECT_FAIL', '').split(','):
        if it.strip():
            sd, times = it.split(':'); 
            if int(sd) == int(seed) and attempt < int(times): raise RuntimeError(f'injected failure seed {seed} attempt {attempt}')
def run_seed17(args):
    """(seed, tag, own) -> episode pickle .scratch/s17a/ep/<tag>_<seed>.pkl (resumable: an existing file is returned as is).
    An exception is retried once; a second failure writes <tag>_<seed>.err.json and returns {'err': True, ...} (the driver counts it, the analysis excludes the seed from ALL conditions). A seed with an .err.json is not retried on resume (delete the file to retry)."""
    seed, tag, own = args; guard17(seed); f = os.path.join(EPD, f'{tag}_{seed}.pkl'); fe = os.path.join(EPD, f'{tag}_{seed}.err.json')
    if os.path.exists(f):
        try: return pickle.load(open(f, 'rb'))
        except Exception: pass
    if os.path.exists(fe): return json.load(open(fe))
    import traceback; t00 = time.process_time(); last = None
    for attempt in (0, 1):
        try: _inject(seed, attempt); return _run_seed17(seed, tag, own, f)
        except Exception as e: last = dict(err=True, seed=int(seed), attempts=attempt + 1, error=repr(e), traceback=traceback.format_exc()[-3000:], cpu_s=time.process_time() - t00)
    json.dump(last, open(fe + f'.{os.getpid()}.tmp', 'w'), indent=1); os.replace(fe + f'.{os.getpid()}.tmp', fe); return last
def _run_seed17(seed, tag, own, f):
    SPEC['own'] = set(own); t00 = time.process_time(); pr = probe_of_lest(); amp = np.array([0.5, 0.5, 0.4]) * pr['amp']
    def go(forced, rep=None):
        reset_probe_globals(); INST[0] = 0; sc = scen(seed, 'abc', None); box = {}
        if rep is not None: sc.perturbations[-1].rep = rep           # only the execution-noise streams change (the plant was already drawn with rep=None)
        def fac(ctx): p = ProbeU(ctx, None, 'U', pr['T'], amp); p.forced = forced; box['p'] = p; return p
        try: tr = run_episode(sc, fac, int(seed))
        except _Done: return None, box['p']
        return _metrics(sc, tr), box['p']
    _, p0 = go(None); rec = p0.rec; C = len(rec['cands']); succ = np.full(C, np.nan); dist = np.full(C, np.nan); inst = np.zeros(C, int); et = np.zeros(C); t1 = time.process_time()
    for c in range(C):
        t = time.process_time(); m, _ = go(rec['cands'][c]); succ[c], dist[c], inst[c] = m['success'], m['min_dist'], m['inst']; et[c] = time.process_time() - t
    rec['cpu']['exec'] = time.process_time() - t1; t1 = time.process_time()
    ids = sorted(set(rec['C8']['R0']) | set(rec['C8']['R1'])); succ_rep = np.full((len(STREAM_REPS), C), np.nan); dist_rep = np.full((len(STREAM_REPS), C), np.nan)
    for r, rp in enumerate(STREAM_REPS):
        for c in ids: m, _ = go(rec['cands'][c], rp); succ_rep[r, c], dist_rep[r, c] = m['success'], m['min_dist']
    rec['cpu']['exec_streams'] = time.process_time() - t1
    rec.update(seed=int(seed), succ=succ, dist=dist, inst=inst, exec_cpu=et, succ_rep=succ_rep, dist_rep=dist_rep, stream_reps=list(STREAM_REPS)); rec['cpu']['total'] = time.process_time() - t00
    pickle.dump(rec, open(f + f'.{os.getpid()}.tmp', 'wb')); os.replace(f + f'.{os.getpid()}.tmp', f); return rec
