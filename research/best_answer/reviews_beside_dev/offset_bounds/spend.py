"""Seconds of the proof alone, by whether it gives a bound: spend.py FROM TO (each kind on a region of its own)"""
import sys,time,warnings,collections; warnings.simplefilter('ignore'); sys.path.insert(0,'ob'); from run import case; import numpy as np
from scipy.stats import chi2; import surpyval.univariate.parametric.fitters._offset_bounds as ob
R=[]
for j in range(int(sys.argv[1]),int(sys.argv[2])):
    nm,D,kw,r,u=case(j)
    try: M=D.fit(offset=True,**kw)
    except Exception: continue
    x=kw['xl'][kw['xl']==kw['xr']]; f1,fl=x.min(),x.max(); al=[.05,.2,.01][j%3 if j%2 else (j//3)%3]
    for what,arg in(('q',.01),('q',.5),('sf',f1-.03*(fl-f1)),('sf',np.quantile(x,.3)),('p',0),('p',1),('p',2)):
        try: o=ob.offset_bounds(M)
        except ValueError: continue
        if o is None: continue
        c=float(chi2.ppf(1-al,1)); T=time.perf_counter(); w=(True,True)
        try: v=o.quantiles(np.array([arg]),None,c,w) if what=='q' else o.band(np.array([arg]),None,'sf',c,w) if what=='sf' else o.parameter(list(M.param_map)[arg],c,w)
        except Exception as e: print('RAISES',j,what,arg,repr(e)); continue
        T=time.perf_counter()-T; ok=v is not None and np.all(~np.isnan(np.asarray(v,float))); R.append((T,ok,j,nm,len(kw['xl']),what,float(arg)))
for ok in(True,False):
    t=np.array([q[0] for q in R if q[1]==ok]); print('gives' if ok else 'leaves',len(t),'median %.2f, 90%% %.2f, most %.2f; over 5 s: %d, over 10 s: %d'%(np.median(t),np.quantile(t,.9),t.max(),(t>5).sum(),(t>10).sum()))
R.sort(reverse=True); print(*R[:12],sep='\n')
