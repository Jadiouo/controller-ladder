"""spike17a integrity check (identity of base episodes, no outcome comparison between conditions): after block 0 of the formal run, re-run the ORDINARY R0 (T-adapt3-full) and R1 (true theta) reference episodes with the spike13b pipeline
(c13.run13) on the first K seeds of the set and require that conditions A and R1 of the stored episodes have identical success. Rule (v10 card): >= 95 % identical, else stop and report.
usage (cwd = .scratch/s17a/run): check_refs17.py <tag> <set: new|smoke> [K=20] [--nw 2] -> prints and writes results/spike17a/check_refs_<tag>.json"""
import sys, os, json, pickle, multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c17a as K, analyze17a as AN
def ref(a): return K.c13.run13(a)
if __name__ == '__main__':
    tag, st = sys.argv[1], sys.argv[2]; Kn = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 20; nw = int(sys.argv[sys.argv.index('--nw') + 1]) if '--nw' in sys.argv else 2
    seeds = [s for s in K.SETS17[st][:Kn] if os.path.exists(os.path.join(K.EPD, f'{tag}_{s}.pkl'))]      # seeds excluded by the exclusion rule (.err.json) have no pickle and are skipped
    recs = [pickle.load(open(os.path.join(K.EPD, f'{tag}_{s}.pkl'), 'rb')) for s in seeds]
    with mp.Pool(nw) as pool: r0 = pool.map(ref, [('adapt3_full', s, 'abc') for s in seeds], chunksize=1); r1 = pool.map(ref, [('R1', s, 'abc') for s in seeds], chunksize=1)
    A = [AN.select(r, 'A', 'c8', 'base') for r in recs]; R1 = [AN.select(r, 'R1', 'c8', 'base') for r in recs]
    out = dict(tag=tag, seeds=seeds, A_identical=sum(float(a) == float(x['success']) for a, x in zip(A, r0)), R1_identical=sum(float(a) == float(x['success']) for a, x in zip(R1, r1)), n=len(seeds))
    out['pass'] = bool(out['A_identical'] >= 0.95 * out['n'] and out['R1_identical'] >= 0.95 * out['n']); print(out)
    json.dump(out, open(os.path.join(K.RES17, f'check_refs_{tag}.json'), 'w'), indent=1)
