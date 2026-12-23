"""spike19 driver (resumable: one pickle per seed in .scratch/s19/ep/<tag>_<seed>.pkl; an existing file is skipped).
usage (cwd = .scratch/s19/run):
  run19.py <set: smoke|cal|new> [--nw N<=4] [--start i] [--stop j] [--tag T] [--block B] [--cap-h H] [--max-err-frac f]
  set=smoke -> the first 5 CAL seeds (1000-1004); set=new -> 710000-710799 (800 seeds; formal run: needs results/spike19/calib.json with a finished tuning, the default calibration path, and the card lock check).
Prints per-seed CPU seconds (process_time of the worker).
Rules (same as spike17a): (1) an episode that raises is retried once, then written as <tag>_<seed>.err.json and excluded from every condition; the driver stops when the err seeds exceed --max-err-frac (default 5 %) of the planned seeds;
(2) any job that includes a seed index >= 50 requires results/spike19/check_refs_<tag>.json with pass=true and n >= 0.9 K (check_refs19.py after block 0); (3) before every block the cumulative worker CPU plus the expected CPU of that block (mean per finished episode) is checked against --cap-h, so the cap is a true hard cap."""
import sys, os, time, argparse, multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'      # one thread per worker: CPU seconds comparable, no oversubscription
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('set'); ap.add_argument('--nw', type=int, default=4); ap.add_argument('--start', type=int, default=0); ap.add_argument('--stop', type=int, default=10 ** 9); ap.add_argument('--tag', default=None)
    ap.add_argument('--block', type=int, default=0); ap.add_argument('--cap-h', type=float, default=36.0); ap.add_argument('--max-err-frac', type=float, default=0.05)
    a = ap.parse_args(); assert a.nw <= 4, 'at most 4 workers'
    import c19 as K
    tag = a.tag or a.set; allseeds = K.SETS19[a.set]; idx = list(range(len(allseeds)))[a.start:a.stop]; t0 = time.time()
    if a.set == 'new':
        bad = [v for v in ('S19_CALIB', 'S19_TEST_SPLIT', 'S19_INJECT_FAIL', 'S19_PLANS', 'SUBF') if v in os.environ]; assert not bad, f'environment variables must be unset for the formal run: {bad}'
        import lock19; e = lock19.verify()
        if e: sys.exit('refuse: pre-registration lock check failed:\n' + '\n'.join(e))
        import json; c = json.load(open(K.CAL_JSON)); assert 'chosen_cal' in c['tune'], 'calib.json is not the product of a finished tuning'
    if max(idx) >= 50:
        import json; fchk = os.path.join(K.RES19, f'check_refs_{tag}.json')
        try: chk = json.load(open(fchk)); okchk = bool(chk.get('pass')) and chk.get('n', 0) >= 0.9 * chk.get('K', 20) and chk.get('tag') == tag
        except Exception: okchk = False
        if not okchk: sys.exit(f'refuse: job reaches seed index >= 50 but {fchk} is missing or has pass != true (run block 0 then check_refs19.py first)')
    job = [(allseeds[i], tag) for i in idx]; seeds = [j[0] for j in job]; print('start', tag, len(seeds), 'seeds', flush=True)
    def used_cpu_h():
        import pickle, glob, json
        return (sum(pickle.load(open(f, 'rb'))['cpu']['total'] for f in glob.glob(os.path.join(K.EPD, f'{tag}_*.pkl'))) + sum(json.load(open(f)).get('cpu_s', 0.0) for f in glob.glob(os.path.join(K.EPD, f'{tag}_*.err.json')))) / 3600
    def n_err(): return sum(os.path.exists(os.path.join(K.EPD, f'{tag}_{sd}.err.json')) for sd in seeds)
    errs = n_err(); print('existing err seeds:', errs, flush=True)
    blocks = [job[i:i + a.block] for i in range(0, len(job), a.block)] if a.block else [job]; done = 0
    for bi, blk in enumerate(blocks):
        if a.block:                                       # hard cap: stop before a block that would (by the mean CPU per finished episode so far) push the total over the cap
            import glob; nfin = len(glob.glob(os.path.join(K.EPD, f'{tag}_*.pkl'))) + len(glob.glob(os.path.join(K.EPD, f'{tag}_*.err.json'))); used = used_cpu_h(); est = used / nfin * len(blk) if nfin else 0.0
            if used + est > a.cap_h: print(f'CPU cap: used {used:.2f} h + next block about {est:.2f} h > {a.cap_h} h: stop before block {bi}', flush=True); break
        with mp.Pool(a.nw) as pool:
            for r in pool.imap_unordered(K.run_seed19, blk, chunksize=1):
                done += 1
                if r.get('err'):
                    errs = n_err(); print(f"ERR seed {r['seed']} after {r['attempts']} attempts ({r['error']}): excluded; err seeds {errs}/{len(seeds)}", flush=True)
                    if errs > a.max_err_frac * len(seeds): sys.exit(f'STOP: {errs} excluded seeds > {a.max_err_frac:.0%} of {len(seeds)} planned: report (resumable)')
                    continue
                c = r['cpu']; print(f"done {done}/{len(seeds)} seed {r['seed']} cpu total {c['total']:.0f}s fs_old {c['fs_old']:.0f} fit {c['fit']:.0f} plan+score {c['plan_score_total']:.0f} exec {c['exec']:.0f} ncand {len(r['cands'])} wall {time.time()-t0:.0f}s", flush=True)
        print(f'block {bi} complete; cumulative CPU {used_cpu_h():.2f} h', flush=True)
    print('ALL DONE', f'{time.time()-t0:.0f}s', flush=True)
