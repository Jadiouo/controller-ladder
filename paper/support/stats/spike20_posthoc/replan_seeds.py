"""Post hoc: success of the three further plannings per episode in spike20 (pools F and L, candidates 8-10),
and how often each disagrees with the first planning (the FS / LS pick among the first eight candidates).
Reads .scratch/s20/ep_formal/formal_*.pkl (the 2,000 formal episodes). Writes replan_seeds.json and replan_seeds.txt.
This script reads the raw per-episode pickles, which are not part of this repository; experiments/spike20/table_from_episodes.py recomputes and checks the same numbers from results/spike20/episodes.csv.gz."""
import glob, json, pickle, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[4]
g = sorted(glob.glob(str(ROOT / '.scratch/s20/ep_formal/formal_*.pkl')))
R = {'F': [], 'L': []}
for f in g:
    d = pickle.load(open(f, 'rb')); s = d['succ']
    for cn, k in (('F', 'FS'), ('L', 'LS')):
        c = d['conds'][k]; first = s[c['pool'][int(np.argmin(c['S'][:, 0]))]]
        R[cn].append([first] + [s[d['pools'][cn][8 + r]] for r in range(3)])
n = len(g); out = {'n': n}; lines = [f'n = {n}']
for cn in R:
    a = 100 * np.array(R[cn], float)
    out[cn] = {'rate_first': float(round(a[:, 0].mean(), 2)), 'rate_further': [float(round(x, 2)) for x in a[:, 1:].mean(0)],
               'flip_vs_first': [float(round(100 * (a[:, j] != a[:, 0]).mean(), 1)) for j in (1, 2, 3)]}
    lines.append(f"{cn}: further plannings {out[cn]['rate_further']} %, flips vs first {out[cn]['flip_vs_first']} %")
p = pathlib.Path(__file__).parent
(p / 'replan_seeds.json').write_text(json.dumps(out, indent=1)); (p / 'replan_seeds.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
