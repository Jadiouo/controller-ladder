"""spike18a: headroom of the IDEALISED whip (no conditions) at plant step SUBF=1 vs SUBF=4. Per-episode driver (resumable).
One process = one SUBF (c10b reads env SUBF at import; this script sets it BEFORE importing and asserts it).
Methods:  adapt  = T-adapt  (spike09b definition: 0.2 s probe + (ls,ms,ds) model fit + replay + planner)
          oracle = T-oracle (spike09b definition: planner gets the true (ls,ms,ds), no probe)
          R0     = current baseline flow (spike10b T-adapt3-full, frozen config results/spike10b/tune_full.json)
          R1     = true-theta flow (spike10b 'cheat-theta': same probe + replay + planner, estimator returns the TRUE theta13)
Condition: always c10b CONDS['none'] = (a, b, c, scale) = (0, 0, 0, 1.0): no sensor noise, no per-link mass / Coulomb friction, no actuator noise.
Seeds: CAL 1000-1049 and the fresh block 880000-880499 ONLY (guard18). Never TEST 0-49 / TEST-B/C/D / HOLD / 707xxx.
Outputs: .scratch/s18a/ep/<method>_s<SUBF>_<seed>.json (skipped if present). Plan caches: .scratch/s18a/plans_s<SUBF>. Run with any cwd (chdirs to .scratch/s18a/run)."""
import os, sys, json, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
S18 = os.path.join(ROOT, '.scratch', 's18a'); RUNDIR = os.path.join(S18, 'run')
CAL18 = list(range(1000, 1050)); NEW18 = list(range(880000, 880500))
METHODS = ('adapt', 'oracle', 'R0', 'R1')
def guard18(seed):
    s = int(seed); assert (1000 <= s <= 1049) or (880000 <= s <= 880499), f'seed {s} not allowed in spike18a (CAL 1000-1049 or new block 880000-880499 only)'
def seed_list(spec, n=None):
    """'cal' | 'new' | 'lo-hi' (inclusive; every seed must pass guard18); n = keep the first n"""
    if spec == 'cal': S = CAL18
    elif spec == 'new': S = NEW18
    else: lo, hi = (int(x) for x in spec.split('-')); S = list(range(lo, hi + 1))
    for s in S: guard18(s)
    return S[:n] if n else S
def ep_path(epdir, method, subf, seed): return os.path.join(epdir, f'{method}_s{subf}_{seed}.json')
G = {}          # per-process globals filled by setup()
def setup(subf):
    os.environ['SUBF'] = str(subf); os.makedirs(RUNDIR, exist_ok=True); os.chdir(RUNDIR)          # MuJoCo writes MUJOCO_LOG.TXT in cwd
    sys.path.insert(0, os.path.join(ROOT, 'spike10b')); import numpy as np, r10b, c10b, c9b
    assert c10b.SUBF == subf, f'SUBF in c10b is {c10b.SUBF}, wanted {subf}: SUBF must be set before c10b is imported (one process per SUBF)'
    pld = os.path.join(S18, f'plans_s{subf}'); os.makedirs(pld, exist_ok=True)           # redirect every plan / estimate cache into .scratch/s18a (no other spike's cache is written)
    old_pl, old_pc = c10b.PL, c9b.PLANS
    for m in list(sys.modules.values()):
        if m is None: continue
        if getattr(m, 'PL', None) == old_pl: m.PL = pld
        if getattr(m, 'PLANS', None) == old_pc: m.PLANS = pld
    c9b.A.PLANS = pld                                                                   # spike09a common (c9a): used by the 'oracle' planner via A.Tuned.plan
    from arena.controllers import whip_teacher as WT; _run = WT.SwingSim.run; nth = int(os.environ.get('S18_ROLLOUT_THREADS', 1))
    WT.SwingSim.run = lambda self, q0, Q, T_end, nthread=4: _run(self, q0, Q, T_end, nthread=nth)       # arena's planner proxy calls mujoco.rollout with nthread=4 by default; one thread per process here so that --nw really bounds the CPU use (results do not depend on it: checked)
    G.update(np=np, r10b=r10b, c10b=c10b, c9b=c9b, pld=pld, SUBF=subf)
    sc = c10b.scen(CAL18[0], 'none', None); env = sc.make_env(); env.reset(CAL18[0])        # preflight: the plant really is integrated with dt/SUBF
    G['plant'] = dict(dt_sim=float(env.robot.dt_sim), substeps=int(env.robot.substeps), timestep=float(env.model.opt.timestep))
    assert abs(G['plant']['timestep'] - 0.0025 / subf) < 1e-12 and G['plant']['substeps'] == 2 * subf, f"plant step check failed: {G['plant']}"
class Cheat:
    """R1 estimator: returns the TRUE theta13 (spike10b step5_ceiling.Cheat)"""
    def __init__(self, th): self.th = G['np'].asarray(th, float)
    def __call__(self, ctx, q0, taus, Qm, Vm): return self.th
def factory(method, seed):
    r10b, c10b, c9b, np = G['r10b'], G['c10b'], G['c9b'], G['np']; c10b.reset_probe_globals()
    if method == 'adapt': return c9b.make_factory('adapt')
    if method == 'oracle': return c9b.make_factory(('oracle', c9b.tvec(c9b.true_chain(int(seed))).tolist()))
    if method == 'R0': return r10b.factory_of(r10b.spec_of('adapt3_full'))
    if method == 'R1':
        pr = r10b.probe_of_lest(); th = c10b.true_theta(int(seed), 'none', None); return r10b.factory_of(('est', f'cheat18_{seed}', Cheat(th), pr['T'], pr['amp']))
    raise ValueError(method)
def run_one(job):
    method, seed, epdir = job; c10b, c9b = G['c10b'], G['c9b']; guard18(seed); p = ep_path(epdir, method, G['SUBF'], seed)
    if os.path.exists(p): return (method, seed, 'skip', None)
    t0, w0 = time.process_time(), time.time()
    try:
        sc = c10b.scen(int(seed), 'none', None); fac = factory(method, seed); c10b.INST[0] = 0
        tr = c10b.run_episode(sc, fac, int(seed)); m = c10b.episode_metrics(sc, tr); inst = int(c10b.INST[0]); c10b.reset_probe_globals()
        rec = dict(method=method, subf=G['SUBF'], seed=int(seed), cond='none', success=m['success'], min_dist=m['min_dist'], hit_speed=m['hit_speed'], energy=m['energy'], diverged=m['diverged'],
                   inst=inst, cpu_s=time.process_time() - t0, wall_s=time.time() - w0, plant=G['plant'])
    except Exception as e:
        rec = dict(method=method, subf=G['SUBF'], seed=int(seed), error=repr(e), cpu_s=time.process_time() - t0); p = p[:-5] + '.err.json'
    tmp = p + f'.{os.getpid()}.tmp'; json.dump(rec, open(tmp, 'w')); os.replace(tmp, p); return (method, seed, 'err' if 'error' in rec else 'ok', rec)
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subf', type=int, required=True, choices=(1, 4)); ap.add_argument('--methods', default='adapt,oracle'); ap.add_argument('--seeds', default='cal', help="cal | new | lo-hi (inclusive)")
    ap.add_argument('--n', type=int, default=None, help='only the first n seeds of the set'); ap.add_argument('--nw', type=int, default=1, help='worker processes (formal run: <= 4)')
    ap.add_argument('--ep-dir', default=os.path.join('.scratch', 's18a', 'ep'), help='relative to the repo root; must stay under .scratch/s18a'); a = ap.parse_args()
    assert a.nw <= 4, 'parallelism above 4 is not allowed here'; ms = a.methods.split(','); assert all(m in METHODS for m in ms), ms
    epdir = os.path.normpath(os.path.join(ROOT, a.ep_dir)); assert epdir.startswith(S18 + os.sep), 'ep-dir must be under .scratch/s18a'; os.makedirs(epdir, exist_ok=True)
    seeds = seed_list(a.seeds, a.n); setup(a.subf)
    jobs = [(m, s, epdir) for s in seeds for m in ms if not os.path.exists(ep_path(epdir, m, a.subf, s))]
    print(f'SUBF={a.subf} plant={G["plant"]} methods={ms} seeds={a.seeds} n={len(seeds)} todo={len(jobs)} of {len(seeds) * len(ms)} (rest already on disk) nw={a.nw}', flush=True)
    t0 = time.time(); nerr = 0
    def report(i, r):
        nonlocal nerr
        m, s, st, rec = r; nerr += st == 'err'
        print(f'[{i}/{len(jobs)}] {m} seed {s} {st}' + (f" succ={rec['success']:.0f} dist={rec['min_dist']:.4f} inst={rec['inst']} cpu={rec['cpu_s']:.1f}s wall={rec['wall_s']:.1f}s" if st == 'ok' else (f" {rec['error']}" if st == 'err' else '')), flush=True)
    if a.nw <= 1:
        for i, j in enumerate(jobs, 1): report(i, run_one(j))
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.nw) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1): report(i, r)
    print(f'done: {len(jobs)} episodes, {nerr} errors, wall {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': main()
