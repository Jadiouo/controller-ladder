"""spike19 integrity check (identity of base episodes, no outcome comparison between conditions): after block 0 of the formal run, re-run the ORDINARY R0 episode with the retuned configuration (c10b.run10, spec ('adapt3', cfg_r0_dt4))
and the ordinary R1 episode (c13.run13) on the first K seeds and require that conditions FS and R1 of the stored episodes have identical success AND identical continuous min tip distance (tolerance 1e-9; the binary outcome alone cannot see a different candidate with the same outcome). Rule: >= 95 % identical, else stop and report.
If it fails: nothing is compared between conditions, so after fixing the cause (a bug, not a result) block 0 may be rerun on the same seeds; the rerun and the reason are one entry of the deviation table. The run script needs n >= 0.9 K identical-checkable seeds (K is stored in the json), so excluded seeds cannot deadlock the check.
usage (cwd = .scratch/s19/run): check_refs19.py <tag> <set: new|smoke> [K=20] [--nw 2] -> prints and writes results/spike19/check_refs_<tag>.json (smoke: .scratch/s19/check_refs_<tag>.json)"""
import sys, os, json, pickle, multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c19 as K, analyze19 as AN
def ref(a):
    kind, seed = a
    if kind == 'R0': return K.run10((('adapt3', K._calib()['cfg_r0_dt4']), seed, None, 'abc', K.c13.ALLOW))
    return K.c13.run13(('R1', seed, 'abc'))
if __name__ == '__main__':
    tag, st = sys.argv[1], sys.argv[2]; Kn = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 20; nw = int(sys.argv[sys.argv.index('--nw') + 1]) if '--nw' in sys.argv else 2
    assert nw <= 4
    seeds = [s for s in K.SETS19[st][:Kn] if os.path.exists(os.path.join(K.EPD, f'{tag}_{s}.pkl'))]      # seeds excluded by the retry rule (.err.json) have no pickle and are skipped
    recs = [pickle.load(open(os.path.join(K.EPD, f'{tag}_{s}.pkl'), 'rb')) for s in seeds]
    with mp.Pool(nw) as pool: r0 = pool.map(ref, [('R0', s) for s in seeds], chunksize=1); r1 = pool.map(ref, [('R1', s) for s in seeds], chunksize=1)
    pk = lambda r, nm: AN.pick(r, nm, 'c8', 'cen'); A = [(AN.succ(r, pk(r, 'FS')), float(r['dist'][pk(r, 'FS')])) for r in recs]; R1 = [(AN.succ(r, pk(r, 'R1')), float(r['dist'][pk(r, 'R1')])) for r in recs]
    same = lambda a, x: float(a[0]) == float(x['success']) and abs(a[1] - float(x['min_dist'])) <= 1e-9
    out = dict(tag=tag, K=Kn, seeds=seeds, FS_identical=sum(same(a, x) for a, x in zip(A, r0)), R1_identical=sum(same(a, x) for a, x in zip(R1, r1)), FS_success_identical=sum(float(a[0]) == float(x['success']) for a, x in zip(A, r0)),
               max_abs_dist_diff_FS=max(abs(a[1] - float(x['min_dist'])) for a, x in zip(A, r0)), max_abs_dist_diff_R1=max(abs(a[1] - float(x['min_dist'])) for a, x in zip(R1, r1)), n=len(seeds))
    out['pass'] = bool(out['n'] >= 0.9 * Kn and out['FS_identical'] >= 0.95 * out['n'] and out['R1_identical'] >= 0.95 * out['n']); print(out)
    dst = K.RES19 if st == 'new' else K.S19; json.dump(out, open(os.path.join(dst, f'check_refs_{tag}.json'), 'w'), indent=1)
