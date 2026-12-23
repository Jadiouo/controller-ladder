"""Post hoc: the four cells and E with the first 8 or all 11 candidates, in the fine and coarse modes; true against fitted parameters (8 candidates). Writes pool_size.json (pool_size.txt is its printout).
This script reads the raw per-episode pickles, which are not part of this repository; experiments/spike20/table_from_episodes.py recomputes and checks the same numbers from results/spike20/episodes.csv.gz."""
import sys,glob,pickle,numpy as np; sys.path.insert(0,'spike19'); sys.path.insert(0,'spike20'); import analyze19 as A
sys.path.insert(0,'spike20'); import analyze20 as A20
print('bootstrap: spike20/analyze20.Boot, 20000 resamples, rng %d, percentile, 95 %%'%A20.BOOT_RNG)
fs=sorted(glob.glob('.scratch/s20/ep_formal/formal_*.pkl')); r0=pickle.load(open(fs[0],'rb'))
recs=[pickle.load(open(f,'rb')) for f in fs]; bt=A20.Boot(len(recs))
def sel(r,name,agg,k):
    c=r['conds'][name]; S=np.minimum(np.asarray(c['S'],float),1.0)[:k]; j,_=A.argsel(S,agg); return r['succ'][int(np.asarray(c['pool'])[j])]
ci=lambda x:(lambda s:'%+.2f [%+.2f, %+.2f]'%(s['est'],s['p025'],s['p975']))(bt.stat(x))
J={}   # full-precision values (pp), written to pool_size.json
for mode in ('fine','coarse'):
  for k in (8,11):
    fS=np.array([sel(r,f'F.S|{mode}','cen',k) for r in recs],float); fM=np.array([sel(r,f'F.M|{mode}','hit06',k) for r in recs],float)
    lS=np.array([sel(r,f'L.S|{mode}','cen',k) for r in recs],float); lM=np.array([sel(r,f'L.M|{mode}','hit06',k) for r in recs],float)
    for nm,x in (('E',fM-lS),('scoring_F',fM-fS),('scoring_L',lM-lS),('est_S',lS-fS)): J[f'{mode}.{k}.{nm}']=bt.stat(x)
    for nm,x in (('F.S',fS),('F.M',fM),('L.S',lS),('L.M',lM)): J[f'{mode}.{k}.level.{nm}']=float(100*x.mean())
    print(mode,k,'levels %.1f %.1f %.1f %.1f'%tuple(100*np.array([fS.mean(),fM.mean(),lS.mean(),lM.mean()])),'| E=FM-LS',ci(fM-lS),'| scoring F',ci(fM-fS),'L',ci(lM-lS),'| est S',ci(lS-fS))
# true parameters as the single model against the fitted single model, same candidate count (the true-parameter pool has 8)
tS=np.array([sel(r,'T.S|fine','cen',8) for r in recs],float); fS8=np.array([sel(r,'F.S|fine','cen',8) for r in recs],float)
print('true 8 vs fitted 8, single, fine: %.1f %.1f | T-F'%(100*tS.mean(),100*fS8.mean()),ci(tS-fS8))
J['fine.8.TS_minus_FS']=bt.stat(tS-fS8); J['fine.8.level.T.S']=float(100*tS.mean())
print('first-8 of F pool == FS stage1 pool:', all(list(np.asarray(r['conds']['F.S|fine']['pool'])[:8])==list(np.asarray(r['conds']['FS']['pool'])[:8]) for r in recs[:200]))
import json,os; json.dump(J,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'pool_size.json'),'w'),indent=1)
