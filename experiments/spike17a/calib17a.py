"""spike17a offline calibration from CAL-only stored data (no simulation, no hold/new/TEST seed touched).
Writes results/spike17a/calib.json:
  (1) isotropic perturbation sizes sigma_C (aligned to the learned members' spread) and sigma_C2 (aligned to the Laplace w=1 spread), in the prior-sd-normalised x-space;
  (2) the primary aggregator (highest mean CAL success over the stored B (learned) and LAP (classical) families, pool c8 and c11, members M3c).
Usage: .venv/bin/python spike17a/calib17a.py"""
import os, sys, json, pickle, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
sys.path.insert(0, os.path.join(ROOT, 'spike15c')); import analyzeB as AB
PSD_X = np.array([0.1155] + [0.60] * 10 + [1.1547, 0.5774])     # generative prior sd in x-space (same constants as spike15d/cls15d.py)
def th2x(th): th = np.asarray(th, float); return np.concatenate([th[..., :1], np.log(th[..., 1:11]), np.log(th[..., 11:12]), th[..., 12:13] * 1e3], -1)
if __name__ == '__main__':
    c = pickle.load(open(os.path.join(ROOT, '.scratch/s15d/cls_cal.pkl'), 'rb')); N = len(c['res'])
    E = np.stack([np.load(os.path.join(ROOT, f'.scratch/s15c/est_cal_m{m}.npy')) for m in range(3)], 1)      # (N,3,13) theta of the 3 frozen nets
    XL = th2x(E); xbar = th2x(E.mean(1))                                                                      # learned centre = mean theta (as spike15c), x-space
    dl = (XL - xbar[:, None, :]) / PSD_X                                                                      # learned member offsets, normalised
    xc = th2x(np.stack([r['center'] for r in c['res']])); xl = th2x(np.stack([r['lap'][:3] for r in c['res']])); dp = (xl - xc[:, None, :]) / PSD_X   # Laplace w=1 member offsets (post-clip), normalised
    rms = lambda d: float(np.sqrt((d ** 2).mean()))
    out = dict(n_cal=N, sigma_C=rms(dl), sigma_C2=rms(dp), ratio_lap_over_learned=rms(dp) / rms(dl),
               per_coord_rms_learned=np.sqrt((dl ** 2).mean((0, 1))).tolist(), per_coord_rms_laplace=np.sqrt((dp ** 2).mean((0, 1))).tolist(),
               norm_learned_mean=float(np.linalg.norm(dl, axis=2).mean()), norm_laplace_mean=float(np.linalg.norm(dp, axis=2).mean()))
    # aggregator: stored CAL data of B (learned, spike15c) and LAP (classical, spike15d), pool c8/c11, members M3c
    def load(p):
        B = pickle.load(open(p, 'rb')); r = B['res']; C = min(len(x['succ']) for x in r)
        return dict(S=np.stack([x['S'][:C] for x in r]), succ=np.stack([x['succ'][:C] for x in r]), base=np.array([x['base'] for x in r]), members=B['members'])
    DB = load(os.path.join(ROOT, '.scratch/s15c/B_cal.pkl')); DL = load(os.path.join(ROOT, '.scratch/s15d/D_LAP_cal.pkl')); tab = {}
    for pn in ('c8', 'c11'):
        for ag in AB.AGGS:
            tab[f'{pn}/{ag}'] = [float(AB.vsucc(D, (pn, 'M3c', ag))[0].mean()) for D in (DB, DL)]
    mean_ = {k: float(np.mean(v)) for k, v in tab.items()}; order = {f'{p}/{a}': i for i, (p, a) in enumerate((p, a) for p in ('c8', 'c11') for a in AB.AGGS)}
    # primary aggregator = highest mean over the four (family, pool) cells by aggregator (ties -> listed order mean, cmean, hit04, hit06, max)
    byagg = {a: float(np.mean([mean_[f'{p}/{a}'] for p in ('c8', 'c11')])) for a in AB.AGGS}
    best = sorted(AB.AGGS, key=lambda a: (-byagg[a], AB.AGGS.index(a)))[0]
    out.update(cal_table_B_LAP=tab, cal_by_aggregator=byagg, primary_aggregator=best)
    os.makedirs(os.path.join(ROOT, 'results/spike17a'), exist_ok=True); json.dump(out, open(os.path.join(ROOT, 'results/spike17a/calib.json'), 'w'), indent=1); print(json.dumps({k: out[k] for k in ('n_cal', 'sigma_C', 'sigma_C2', 'ratio_lap_over_learned', 'norm_learned_mean', 'norm_laplace_mean', 'cal_by_aggregator', 'primary_aggregator')}, indent=1)); print(json.dumps(tab, indent=0))
