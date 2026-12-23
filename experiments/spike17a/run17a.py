"""spike17a driver (resumable: one pickle per seed in .scratch/s17a/ep/<tag>_<seed>.pkl; an existing file is skipped).
usage (cwd = .scratch/s17a/run):
  run17a.py <set: smoke|cal|new> <own: core|all|none|name,name,...> [--nw N<=4] [--start i] [--stop j] [--tag T]
  set=smoke -> the first 5 CAL seeds (1000-1004); set=new -> 707000-707499; seeds are processed in index order, in blocks, so a stop leaves complete blocks.
  own = conditions that also get member-own-best candidates (pool c11); F always has its 3 CMA restarts.
Prints per-seed CPU seconds (process_time of the worker) and a one-line summary.
Additional rules: (1) an episode that raises is retried once, then written as <tag>_<seed>.err.json and excluded from every condition; the driver stops when the number of err seeds exceeds --max-err-frac (default 5 %) of the planned seeds;
(2) any job that includes a seed index >= 50 requires results/spike17a/check_refs_<tag>.json with pass=true and n>=19 (20 seeds minus at most one excluded) (the integrity check after block 0)."""
import sys, os, time, argparse, multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'      # one thread per worker: CPU seconds are then comparable and workers do not oversubscribe
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('set'); ap.add_argument('own'); ap.add_argument('--nw', type=int, default=4); ap.add_argument('--start', type=int, default=0); ap.add_argument('--stop', type=int, default=10 ** 9); ap.add_argument('--tag', default=None); ap.add_argument('--block', type=int, default=0, help='run in sequential blocks of this many seeds; before each block check the cumulative-CPU cap; a stop leaves complete blocks only'); ap.add_argument('--cap-h', type=float, default=26.0, help='stop before a new block once the summed worker CPU of the finished episodes of this tag exceeds this many hours'); ap.add_argument('--n2', type=int, default=0, help='(unused in the formal run; 0)'); ap.add_argument('--max-err-frac', type=float, default=0.05, help='stop when more than this fraction of the planned seeds ended in .err.json (card: 5 %%)')
    a = ap.parse_args(); assert a.nw <= 4, 'at most 4 workers'
    import c17a as K
    own = {'core': K.OWN_CORE, 'all': K.OWN_ALL, 'none': set()}.get(a.own, None)
    if own is None: own = set(a.own.split(','))
    tag = a.tag or a.set; allseeds = K.SETS17[a.set]; idx = list(range(len(allseeds)))[a.start:a.stop]; t0 = time.time()
    if max(idx) >= 50:                                   # the integrity check (b) must have passed before any episode with index >= 50 is run
        import json; fchk = os.path.join(K.RES17, f'check_refs_{tag}.json')
        try: chk = json.load(open(fchk)); okchk = bool(chk.get('pass')) and chk.get('n', 0) >= 19 and chk.get('tag') == tag
        except Exception: okchk = False
        if not okchk: sys.exit(f'refuse: job reaches seed index >= 50 but {fchk} is missing or has pass != true (run block 0 then check_refs17.py first)')
    job = [(allseeds[i], tag, sorted(own) if (a.n2 == 0 or i < a.n2) else sorted(K.OWN_CORE)) for i in idx]; seeds = [j[0] for j in job]; print('start', tag, len(seeds), 'seeds, own =', sorted(own), 'n2 =', a.n2, flush=True)
    def used_cpu_h():
        import pickle, glob
        import json
        return (sum(pickle.load(open(f, 'rb'))['cpu']['total'] for f in glob.glob(os.path.join(K.EPD, f'{tag}_*.pkl'))) + sum(json.load(open(f)).get('cpu_s', 0.0) for f in glob.glob(os.path.join(K.EPD, f'{tag}_*.err.json')))) / 3600
    def n_err(): return sum(os.path.exists(os.path.join(K.EPD, f'{tag}_{sd}.err.json')) for sd in seeds)
    errs = n_err(); print('existing err seeds:', errs, flush=True)
    blocks = [job[i:i + a.block] for i in range(0, len(job), a.block)] if a.block else [job]; done = 0
    for bi, blk in enumerate(blocks):
        if a.block and used_cpu_h() > a.cap_h: print(f'CPU cap reached ({used_cpu_h():.2f} h > {a.cap_h} h): stop before block {bi}', flush=True); break
        with mp.Pool(a.nw) as pool:
            for r in pool.imap_unordered(K.run_seed17, blk, chunksize=1):
                done += 1
                if r.get('err'):
                    errs = n_err(); print(f"ERR seed {r['seed']} after {r['attempts']} attempts ({r['error']}): excluded; err seeds {errs}/{len(seeds)}", flush=True)
                    if errs > a.max_err_frac * len(seeds): sys.exit(f'STOP: {errs} excluded seeds > {a.max_err_frac:.0%} of {len(seeds)} planned (resumable)')
                    continue
                c = r['cpu']; print(f"done {done}/{len(seeds)} seed {r['seed']} cpu total {c['total']:.0f}s fit {c['fit']:.0f} plan+score {c['plan_score_total']:.0f} exec {c['exec']:.0f} ncand {len(r['cands'])} wall {time.time()-t0:.0f}s", flush=True)
        print(f'block {bi} complete; cumulative CPU {used_cpu_h():.2f} h', flush=True)
    print('ALL DONE', f'{time.time()-t0:.0f}s', flush=True)
