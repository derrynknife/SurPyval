"""A fit below the flat limit, told as what?  Ordinary counts: group 1 entered
just before it failed, group 0 failed early and ran on.  True limit in closed
form (each group: failures over time watched, in log age)."""
import sys,warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression import _no_maximum as nm
r=nm.windowed_proof; seen=[]
def spy(m,rows):
    p=r(m,rows); seen.append(p); return p
nm.windowed_proof=spy
for run in (3,6,10,20):
  for gap in (1e-4,1e-5,1e-6,1e-7):
    x=np.r_[1.3,np.full(run,10.),4.,6.]; c=np.r_[0,np.ones(run,int),0,0]; tl=np.r_[1.,np.ones(run),4.-gap,6.-gap]; Z=np.r_[np.zeros(run+1),1.,1.]
    y,t=np.log(x),np.log(tl); lim=0
    slope=0
    for g in (0,1):
        i=Z==g; D=(c[i]==0).sum(); T=(y-t)[i].sum(); q=D/T; lim+=D*np.log(q)-D-y[i][c[i]==0].sum()
        slope+=np.sum((c[i]==0)*((y[i]-0)/q+1/q**2))-np.sum((y[i]**2-t[i]**2)/2+(y-t)[i]/q)
    seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.LogNormalAFT.fit(x=x,c=c,tl=tl,Z=Z[:,None]); ll=-m.neg_ll(); st=str(getattr(m,"maximum",None) or getattr(m,"verified",None))
        except Exception as e: print(run,gap,"limit %.6f slope %.3g"%(lim,slope),"told",seen[:1],type(e).__name__,str(e)[:110]); continue
    print(run,gap,"limit %.6f slope %.3g"%(lim,slope),"told",[(p.why,p.exists,p.to_beat and -p.to_beat) if p else p for p in seen[:1]],"fit %.6f"%ll,"below" if ll<lim-1e-9 else "above",st[:80],"| warnings:",[str(v.message)[:110] for v in w])
