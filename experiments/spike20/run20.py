"""spike20 driver (resumable: one pickle per seed in .scratch/s20/ep[_formal]/<tag>_<seed>.pkl; an existing file is skipped; a failed seed leaves <tag>_<seed>.err.json).
usage (cwd = .scratch/s20/run):
  run20.py <set: smoke|pilot|seen|formal> [--nw N<=4] [--start i] [--stop j] [--tag T] [--block B] [--cap-h H] [--max-err-frac f] [--groups a,b,c] [--no-orig-members]
PILOT sets (smoke = 707000-707004, pilot = 707000-707099, seen = 707000-707499): only the already-seen follow-up seeds (c20.guard20); never a conclusion.
FORMAL set (711000-712999, n = 2000): refuses to start unless results/spike20/lock.json exists and every hash in it matches (lock20.verify; the lock is made by the author before the run, NEVER by this code);
  the environment variables S20_* / SUBF must be unset; a job that reaches seed index >= 50 needs results/spike20/check_refs_<tag>.json with pass = true (check_refs20.py after block 0); defaults: tag 'formal', CPU cap 140 h, plan / episode dirs plans_formal / ep_formal.
Rules (card section 5): (1) an episode that raises is retried once, then written as <tag>_<seed>.err.json and EXCLUDED from every condition; the driver stops when the excluded seeds exceed --max-err-frac (default 5 %) of the planned seeds;
(2) 4 workers, 1 BLAS thread each; (3) before every block the cumulative worker CPU plus the expected CPU of that block (mean per finished episode) is checked against --cap-h (hard cap);
(4) nothing is printed or stored about outcomes: only error counts and CPU seconds; MuJoCo warnings of the workers are sent to /dev/null (they are counted per scoring cell in the stored records)."""
import sys, os, time, argparse, glob, pickle, json
from concurrent.futures import ProcessPoolExecutor, as_completed
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def _worker_init(formal):
    fd = os.open(os.devnull, os.O_WRONLY); os.dup2(fd, 2); os.close(fd)             # MuJoCo prints its warnings to fd 2: not into the log
    import c20; c20._init_worker(formal)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('set'); ap.add_argument('--nw', type=int, default=4); ap.add_argument('--start', type=int, default=0); ap.add_argument('--stop', type=int, default=10 ** 9); ap.add_argument('--tag', default=None)
    ap.add_argument('--block', type=int, default=0); ap.add_argument('--cap-h', type=float, default=None); ap.add_argument('--max-err-frac', type=float, default=0.05); ap.add_argument('--groups', default=None); ap.add_argument('--no-orig-members', action='store_true')
    a = ap.parse_args(); assert a.nw <= 4, 'at most 4 workers'; formal = a.set == 'formal'
    if formal:
        bad = [v for v in ('S20_PLANS', 'S20_EP', 'S20_INJECT_FAIL', 'SUBF', 'S19_CALIB', 'S19_PLANS', 'S19_TEST_SPLIT', 'S19_INJECT_FAIL') if v in os.environ]; assert not bad, f'environment variables must be unset for the formal run: {bad}'
        import lock20; e = lock20.verify()
        if e: sys.exit('refuse: pre-registration lock check failed:\n' + '\n'.join(e))
        os.environ['S20_EP'] = 'ep_formal'; os.environ['S20_PLANS'] = 'plans_formal'
        if a.groups or a.no_orig_members: sys.exit('refuse: the formal run takes no --groups / --no-orig-members (the lock covers the full program)')
    import c20 as K
    if formal: K.enable_formal()                      # verifies the lock once more, then (and only then) opens the seed guard to 711000-712999
    tag = a.tag or ('formal' if formal else a.set); cap = a.cap_h if a.cap_h is not None else (140.0 if formal else 8.0); allseeds = K.SETS20[a.set]; idx = list(range(len(allseeds)))[a.start:a.stop]; t0 = time.time()
    opts = dict(groups=set(a.groups.split(',')) if a.groups else None, orig_members=not a.no_orig_members)
    if formal:
        assert tag == 'formal' or tag.startswith('formal'), 'formal run: tag must start with formal'
        if max(idx) >= 50:
            fchk = os.path.join(K.RES20, f'check_refs_{tag}.json')
            try: chk = json.load(open(fchk)); okchk = bool(chk.get('pass')) and chk.get('n', 0) >= 0.9 * chk.get('K', 20) and chk.get('tag') == tag
            except Exception: okchk = False
            if not okchk: sys.exit(f'refuse: job reaches seed index >= 50 but {fchk} is missing or has pass != true (run block 0 then check_refs20.py first)')
    job = [(allseeds[i], tag, opts) for i in idx]; seeds = [j[0] for j in job]; print('start', tag, len(seeds), 'seeds, cap', cap, 'h', 'opts', opts, flush=True)
    def used_cpu_h():
        return (sum(pickle.load(open(f, 'rb'))['cpu']['total'] for f in glob.glob(os.path.join(K.EP20, f'{tag}_*.pkl'))) + sum(json.load(open(f)).get('cpu_s', 0.0) for f in glob.glob(os.path.join(K.EP20, f'{tag}_*.err.json')))) / 3600
    def n_err(): return sum(os.path.exists(os.path.join(K.EP20, f'{tag}_{sd}.err.json')) for sd in seeds)
    errs = n_err(); print('existing err seeds:', errs, flush=True)
    bsz = a.block or 8 * a.nw; blocks = [job[i:i + bsz] for i in range(0, len(job), bsz)]; done = 0
    for bi, blk in enumerate(blocks):
        nfin = len(glob.glob(os.path.join(K.EP20, f'{tag}_*.pkl'))) + len(glob.glob(os.path.join(K.EP20, f'{tag}_*.err.json'))); used = used_cpu_h(); est = used / nfin * len(blk) if nfin else 0.0
        if used + est > cap: print(f'CPU cap: used {used:.2f} h + next block about {est:.2f} h > {cap} h: stop before block {bi}', flush=True); break
        with ProcessPoolExecutor(a.nw, initializer=_worker_init, initargs=(formal,)) as pool:       # a killed worker raises BrokenProcessPool (resumable) instead of hanging as mp.Pool does
            for fu in as_completed([pool.submit(K.run_seed20, j) for j in blk]):
                r = fu.result()
                done += 1
                if r.get('err'):
                    errs = n_err(); print(f"ERR seed {r['seed']} after {r['attempts']} attempts ({r['error'][:120]}): excluded; err seeds {errs}/{len(seeds)}", flush=True)
                    if errs > a.max_err_frac * len(seeds): pool.shutdown(wait=False, cancel_futures=True); sys.exit(f'STOP: {errs} excluded seeds > {a.max_err_frac:.0%} of {len(seeds)} planned: report (resumable)')
                    continue
                c = r['cpu']; print(f"done {done}/{len(seeds)} seed {r['seed']} cpu total {c['total']:.0f}s fit {c['fit']:.0f} plan+score {c['plan_score_total']:.0f} exec {c['exec']:.0f} ncand {len(r['cands'])} nscores {c['n_scores']} wall {time.time()-t0:.0f}s", flush=True)
        print(f'block {bi} complete; cumulative CPU {used_cpu_h():.2f} h', flush=True)
    print('ALL DONE', f'{time.time()-t0:.0f}s', flush=True)
