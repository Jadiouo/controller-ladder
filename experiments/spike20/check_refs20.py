"""spike20 integrity check (model: spike19/check_refs19.py; identity of base episodes, no comparison between conditions): after block 0 of the formal run, re-run the ORDINARY R0 episode with the retuned configuration (c10b.run10, spec ('adapt3', cfg_r0_dt4))
and the ordinary R1 episode (c13.run13) on the first K seeds and require that the stored conditions FS (R0, coarse, 8 candidates, argmin of the centre score) and T.S|coarse (R1, same rule) have identical success AND identical continuous min tip distance (tolerance 1e-9).
Rule: >= 95 % identical, else stop and report. If it fails nothing is compared between conditions; after fixing the cause (a bug, not a result) block 0 may be rerun on the same seeds (one entry of the deviation table). The run script needs n >= 0.9 K checkable seeds.
usage (cwd = .scratch/s20/run): check_refs20.py <tag> <set: formal|pilot|smoke> [K=20] [--nw 2] [--dir ep] -> prints and writes results/spike20/check_refs_<tag>.json (pilot / smoke: .scratch/s20/check_refs_<tag>.json).
The formal set needs the lock (c20.enable_formal) exactly like run20.py; the episodes of the check re-use the seeds of the stored block 0 only."""
import sys, os, json, pickle, multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FORMAL = len(sys.argv) > 2 and sys.argv[2] == 'formal'
def _init(formal):
    fd = os.open(os.devnull, os.O_WRONLY); os.dup2(fd, 2); os.close(fd)
    import c20; c20._init_worker(formal)
def ref(a):
    import c20 as K
    kind, seed = a
    if kind == 'R0': return K.K.run10((('adapt3', K.K._calib()['cfg_r0_dt4']), seed, None, 'abc', K.c13.ALLOW))
    return K.c13.run13(('R1', seed, 'abc'))
def pick_c8(rec, name):
    import numpy as np
    c = rec['conds'][name]; S = np.minimum(np.asarray(c['S'], float), 1.0)[:c['n8'], 0]; j = int(np.argmin(S)); return int(np.asarray(c['pool'])[j])
if __name__ == '__main__':
    tag, st = sys.argv[1], sys.argv[2]; Kn = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 20; nw = int(sys.argv[sys.argv.index('--nw') + 1]) if '--nw' in sys.argv else 2; dirname = sys.argv[sys.argv.index('--dir') + 1] if '--dir' in sys.argv else None
    assert nw <= 4
    if FORMAL:
        for v in ('S20_PLANS', 'S20_EP', 'S20_INJECT_FAIL', 'SUBF'): assert v not in os.environ, f'{v} must be unset for the formal check'
        import lock20; e = lock20.verify()
        if e: sys.exit('refuse: pre-registration lock check failed:\n' + '\n'.join(e))
        os.environ['S20_EP'] = 'ep_formal'; os.environ['S20_PLANS'] = 'plans_formal'
    elif dirname: os.environ['S20_EP'] = dirname
    import c20 as K
    if FORMAL: K.enable_formal()
    seeds = [s for s in K.SETS20[st][:Kn] if os.path.exists(os.path.join(K.EP20, f'{tag}_{s}.pkl'))]      # seeds excluded by the retry rule (.err.json) have no pickle and are skipped
    recs = [pickle.load(open(os.path.join(K.EP20, f'{tag}_{s}.pkl'), 'rb')) for s in seeds]
    with mp.Pool(nw, initializer=_init, initargs=(FORMAL,)) as pool: r0 = pool.map(ref, [('R0', s) for s in seeds], chunksize=1); r1 = pool.map(ref, [('R1', s) for s in seeds], chunksize=1)
    A = [(float(r['succ'][pick_c8(r, 'FS')]), float(r['dist'][pick_c8(r, 'FS')])) for r in recs]; R1 = [(float(r['succ'][pick_c8(r, 'T.S|coarse')]), float(r['dist'][pick_c8(r, 'T.S|coarse')])) for r in recs]
    same = lambda a, x: float(a[0]) == float(x['success']) and abs(a[1] - float(x['min_dist'])) <= 1e-9
    out = dict(tag=tag, K=Kn, seeds=seeds, FS_identical=sum(same(a, x) for a, x in zip(A, r0)), R1_identical=sum(same(a, x) for a, x in zip(R1, r1)), FS_success_identical=sum(float(a[0]) == float(x['success']) for a, x in zip(A, r0)),
               max_abs_dist_diff_FS=max(abs(a[1] - float(x['min_dist'])) for a, x in zip(A, r0)), max_abs_dist_diff_R1=max(abs(a[1] - float(x['min_dist'])) for a, x in zip(R1, r1)), n=len(seeds))
    out['pass'] = bool(out['n'] >= 0.9 * Kn and out['FS_identical'] >= 0.95 * out['n'] and out['R1_identical'] >= 0.95 * out['n']); print(out)
    dst = K.RES20 if FORMAL else K.S20; os.makedirs(dst, exist_ok=True); json.dump(out, open(os.path.join(dst, f'check_refs_{tag}.json'), 'w'), indent=1)
