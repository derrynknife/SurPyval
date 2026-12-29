"""Seconds the proof takes before it says nothing: refuse.py J KEY (each a fresh fit)"""
import sys,time,json,warnings; warnings.simplefilter('ignore'); sys.path.insert(0,'ob'); from run import case
import surpyval.univariate.parametric.fitters._offset_bounds as ob
A=sys.argv[1:]; L=[json.loads(s) for s in open('ob/ob.jl')]
def tm(cls,n):
    f=getattr(cls,n)
    def g(*a,**k):
        t=time.perf_counter()
        try: r=f(*a,**k); w='gives'; return r
        except BaseException as e: w='leaves: '+str(e); raise
        finally: print('     %s %.2f s %s'%(n,time.perf_counter()-t,w))
    setattr(cls,n,g)
for n in('__init__','survival','quantile','param','beyond','walls','holds'):
    if n in ob._Proven.__dict__: tm(ob._Proven,n)
for j,k in zip(A[::2],A[1::2]):
    j=int(j); d=L[j]; nm,D,kw,r,u=case(j); M=D.fit(offset=True,**kw); a,b=k.split(':'); t=time.perf_counter()
    o=M.cb([float(b)],on='sf',alpha_ci=d['al'],method='lr') if a=='sf' else M.quantile_cb(float(b),alpha_ci=d['al'],method='lr')
    print(j,nm,d['m'],k,'%.2f s'%(time.perf_counter()-t),o,flush=True)
