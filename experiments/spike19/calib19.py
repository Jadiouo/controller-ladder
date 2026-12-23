"""spike19 calibration file (no simulation). results/spike19/calib.json holds the constants the card fixes BEFORE the run:
  cfg_r0_dt4            = the 'chosen' configuration written by tune19.py (R0 tuned at plant step dt/4), copied verbatim, never edited by hand
  cfg_r0_dt2_old        = results/spike10b/tune_full.json['chosen'] (the configuration of the paper, tuned at dt/2), for FS-old
  sigma_C, sigma_C2     = results/spike17a/calib.json (isotropic perturbation sizes: learned spread / Laplace spread, in prior-sd units; computed from CAL stored data in spike17a)
  agg_FM = hit06, agg_LM = max   = the aggregators of C-ens (spike15d/D_selection.json: LAP/c11/M3c/hit06) and B (spike15c/B_selection.json: c11/M3c/max); no new selection is made
  agg_sens = hit06 for LM, for the common-aggregator sensitivity
The file is never overwritten. --provisional writes .scratch/s19/calib_smoke.json with cfg_r0_dt4 := the OLD configuration (smoke tests before the retuning has finished; never used for the formal run).
usage: calib19.py [--provisional]"""
import os, sys, json, hashlib
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..'))
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
if __name__ == '__main__':
    prov = '--provisional' in sys.argv; old = json.load(open(os.path.join(ROOT, 'results/spike10b/tune_full.json')))['chosen']; c17 = json.load(open(os.path.join(ROOT, 'results/spike17a/calib.json')))
    if prov: new, tune, out = old, dict(provisional=True), os.path.join(ROOT, '.scratch/s19/calib_smoke.json')
    else:
        ft = os.path.join(ROOT, 'results/spike19/tune_full_dt4.json'); t = json.load(open(ft)); assert 'chosen' in t, 'tune19.py has not finished (no chosen configuration)'
        new = t['chosen']; out = os.path.join(ROOT, 'results/spike19/calib.json'); assert not os.path.exists(out), f'{out} exists and is never overwritten'
        ref = next(v for k, v in t['cache'].items() if k.startswith('ref old cfg'))
        tune = dict(file='results/spike19/tune_full_dt4.json', sha256=sha(ft), episodes=t['episodes'], wall_s=t['wall'], chosen_cal=t['chosen_cal'], old_cfg_at_dt4_cal=ref['succ'], subf=t['subf'])
    d = dict(cfg_r0_dt4=new, cfg_r0_dt2_old=old, tune=tune, sigma_C=c17['sigma_C'], sigma_C2=c17['sigma_C2'], sigma_source='results/spike17a/calib.json (sha256 %s)' % sha(os.path.join(ROOT, 'results/spike17a/calib.json')),
             agg_FM='hit06', agg_LM='max', agg_sens='hit06', hit_threshold_m=0.06, same_probe_as_lest=(float(new['T']), float(new['amp'])) == (0.6, 0.6))
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(d, open(out, 'w'), indent=1); print('wrote', out); print(json.dumps({k: d[k] for k in ('cfg_r0_dt4', 'tune', 'same_probe_as_lest')}, indent=1, default=str))
