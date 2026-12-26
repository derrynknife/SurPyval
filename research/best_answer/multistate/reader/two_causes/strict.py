"""Where none is claimed: the limit H itself, how near the search came to it, and that it stayed below. Theorem 25: H from the shares seen; 26 (and 20 of that form): one cause at one age t, the other's law free."""
import glob; from claims import *
from scipy.optimize import minimize
rows=[json.loads(l) for f in glob.glob("o.*") for l in open(f)]; out=[]
for o in rows:
    if o["exists"] is not False: continue
    r,lo,hi,c=sample(o["s"]); pair=o["pair"].split("/"); laws=[KIND[p] for p in pair]; given=[p=="Exponential" for p in pair]; y1,y2=np.log(lo),np.log(hi); n=np.ones(len(c)); best=-np.inf; jac=-y1[(lo==hi)&(c>=0)].sum()
    for k in (0,1):
        own=c==k; j=1-k
        if (own&(y1==y2)).any(): continue
        L,R=y1[own].max(),y2[own].min()
        if not L<R: continue
        ts=np.linspace(max(L,y2.min()-3),R,41)[1:-1]
        lf,ls,_=LAW[laws[j]]
        def F(v,t):  # all of k at t
            a,b=v[0],1. if given[j] else np.exp(v[1]); S=lambda y:np.exp(ls(a+b*y)); q=0.
            for l,h,i in zip(y1,y2,c):
                if i==k: q+=ls(a+b*t) if l<t<=h else -1e6
                elif i<0: q+=ls(a+b*l) if l<=t else -1e6
                elif l==h: q+=lf(a+b*l)+np.log(b) if l<=t else -1e6
                else: q+=np.log(max(S(l)-S(min(h,t)),0)+1e-300) if l<t else -1e6
            return -q
        for t in np.r_[ts,R]:
            if max(F([0,0],t),F([-1,0],t))>9e5: continue
            for a0,b0 in ((0,0),(-2,.7),(-3,1.3)):
                f=lambda v:F(v[:2],np.clip(v[2],L+1e-12,R)); u=minimize(f,[a0,b0,t],method="Nelder-Mead",options=dict(maxiter=900,xatol=1e-10,fatol=1e-13))
                if -u.fun>best: best=-u.fun
    win=(c>=0).all() or True; H=None
    if o["th"].endswith("25"): from collections import Counter as K; k_=K(c.tolist()); H=sum(v*np.log(v/len(c)) for v in k_.values())
    v=[q[1]-jac for q in o["caps"]]; top=max(best,H if H is not None else -np.inf); print(o["s"],o["pair"],o["th"],"limit",round(top,9),"left",["%.2e"%(top-q) for q in v],"OVER" if max(v)>top+2e-9 else "",flush=True)
