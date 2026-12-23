"""spike19 step 1: re-tune R0 (T-adapt3-full) with the plant integrated at dt/4 (SUBF=4), the SAME step size as every evaluation. It is spike10b/step1b_tune.py (pm = full, condition abc, CAL 1000-1049, greedy stages A..F,
fitness key = (CAL success, -min_dist)) run unchanged except for: (1) SUBF = 4 (asserted; spike10b tuned at SUBF = 2), (2) results go to results/spike19/tune_full_dt4.json and plans to .scratch/s19/plans_tune
(nothing of spike10b is touched), (3) <= 4 workers, (4) the two reference evaluations of step1b (T-adapt, T-adapt2) are skipped (they never influence the chosen configuration) and ONE evaluation of the OLD
chosen configuration at dt/4 is added for the record (ref old@dt4, not used in the greedy search), (5) --max-new N stops after N new evaluations (speed measurement; no 'chosen' is written; resumable).
The output is used as it is (card: 'the tuning procedure's output, never edited by hand'). Only CAL seeds.
usage (cwd = .scratch/s19/run):  tune19.py [--nw 4] [--max-new N]"""
import sys, os, time, json, argparse, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ.pop('SUBF', None)
import c19
from c19 import *
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nw', type=int, default=4); ap.add_argument('--max-new', type=int, default=10 ** 9); ap.add_argument('--out', default='tune_full_dt4.json'); a = ap.parse_args(); assert a.nw <= 4
    assert c10b.SUBF == 4, f'SUBF must be 4, is {c10b.SUBF}'
    pm, cond = 'full', 'abc'; S = list(range(1000, 1050)); c10b.guard(S); f = os.path.join(RES19, a.out)
    st = json.load(open(f)) if os.path.exists(f) else dict(cache={}, log=[], episodes=0, wall=0.0, cpu_s=0.0, subf=c10b.SUBF)
    assert st.get('subf', 4) == 4
    pool = mp.Pool(a.nw); t0 = time.time(); w0 = st['wall']; items = [(s, cond) for s in S]; newevals = [0]
    class Stop(Exception): pass
    def ev(spec, name):
        k = name + '|' + json.dumps(spec, sort_keys=True, default=str)
        if k not in st['cache']:
            if newevals[0] >= a.max_new: raise Stop()
            t1 = time.time(); r = pool.map(run10, [(spec, s, None, c) for s, c in items], chunksize=1); su = np.array([x['success'] for x in r]); newevals[0] += 1
            st['cache'][k] = dict(name=name, spec=spec, succ=float(su.mean()), min_dist=float(np.nanmean([x['min_dist'] for x in r])), inst=float(np.mean([x['inst'] > 0 for x in r])), diverged=float(np.mean([x['diverged'] for x in r])), wall_s=time.time() - t1)
            st['episodes'] += len(S); st['log'].append(dict(name=name, succ=st['cache'][k]['succ'], min_dist=st['cache'][k]['min_dist'], episodes_so_far=st['episodes'], wall_s=st['cache'][k]['wall_s'])); st['wall'] = w0 + time.time() - t0
            json.dump(st, open(f + '.tmp', 'w'), indent=1, default=str); os.replace(f + '.tmp', f); print(name, st['cache'][k]['succ'], round(st['cache'][k]['min_dist'], 4), st['episodes'], f"{st['cache'][k]['wall_s']:.0f}s this eval, {st['wall']:.0f}s total", flush=True)
        return st['cache'][k]
    key = lambda e: (round(e['succ'], 6), -e['min_dist'])
    try:
        ev(('adapt3', dict(CFG_OLD)), 'ref old cfg @dt/4 (not used in the search)')
        B = {**A3_BASE, 'pm': pm, 'fr_sd': 1.0, 'preg': 1.0}; best = dict(cfg=B, **ev(('adapt3', B), 'base'))
        def tryc(name, **kw):
            global best
            cfg = {**best['cfg'], **kw}; e = ev(('adapt3', cfg), name); e['cfg'] = cfg
            if key(e) > key(best): best = e
        for T, amp in [(0.2, 0.6), (0.4, 1.0), (0.6, 0.6), (0.6, 1.0)]: tryc(f'A T={T} amp={amp}', T=T, amp=amp)
        tryc('B linear', loss='linear'); tryc('B soft_l1 fs=3', f_scale=3.0); tryc('C sq=.003 sv=.03', sq=0.003, sv=0.03); tryc('C sq=.03 sv=.3', sq=0.03, sv=0.3)
        tryc('D preg=0.3', preg=0.3); tryc('D preg=3', preg=3.0); tryc('D fr_sd=0.5', fr_sd=0.5); tryc('D fr_sd=0 (free friction)', fr_sd=0.0)
        tryc('E ngrid=9 nstart=6 nfev=50', ngrid=9, nstart=6, nfev=50)
        b = best['cfg']; tryc('F T/2', T=round(b['T'] * 0.75, 3)); tryc('F amp x1.5', amp=b['amp'] * 1.5)
        st['chosen'] = best['cfg']; st['chosen_cal'] = best['succ']; st['wall'] = w0 + time.time() - t0; json.dump(st, open(f, 'w'), indent=1, default=str); print('chosen', best['cfg'], best['succ'], 'episodes', st['episodes'])
    except Stop:
        st['wall'] = w0 + time.time() - t0; json.dump(st, open(f, 'w'), indent=1, default=str); print(f'STOPPED after {newevals[0]} new evaluations (--max-new); {st["episodes"]} episodes, {st["wall"]:.0f}s; no chosen configuration written (resumable)')
