# cif LR bounds of fits with theta under a third of its error; seeds 0-1499 fixed first; beside a profile of my own
import warnings; warnings.simplefilter("ignore")
import numpy as np, sys; from scipy.optimize import brentq, minimize_scalar; from surpyval.recurrent import MusaOkumoto as M
G0=[0]+list(np.geomspace(1e-9,1,250)); n=0; bad=[]
part=int(sys.argv[1])
for s in range(part*500,part*500+500):
    r=np.random.default_rng([93,s]); x=[];i=[];c=[]
    for j in range(2):
        m=r.poisson(12); x+=[*np.sort(r.uniform(0,10,m)),10.]; i+=[j]*(m+1); c+=[0]*m+[1]
    try: q=M.fit(x,i=i,c=c)
    except Exception: continue
    a,b=q.params
    if q.maximum=="no finite maximum": continue
    X=np.array(x); e=np.array(c)==1
    A=lambda a,b:(np.log1p(a*b*X[e])/b if b>0 else a*X[e]).sum()-np.sum(np.log(a)-np.log1p(a*b*X[~e]))
    I=1/a**2
    try: se=q.standard_errors()[1]
    except Exception: se=np.nan
    if se==se and b>se/3: continue
    n+=1; best=A(a,b)
    for t in(2.,4.,8.):
        def h(L):
            f=lambda b:A(np.expm1(b*L)/(b*t) if b>0 else L/t,b); v=[f(g) for g in G0]; k=int(np.argmin(v))
            return 2*(min(v[k],minimize_scalar(f,bounds=(G0[max(k-1,0)],G0[min(k+1,250)]),method="bounded",options=dict(xatol=1e-13)).fun)-best)-3.841458820694124
        L0=float(np.log1p(a*b*t)/b); own=[brentq(h,L0/5,L0,rtol=1e-8),brentq(h,L0,L0*5,rtol=1e-8)]
        got=np.ravel(q.cif_cb([t],method="lr"))
        if not np.allclose(got,own,rtol=2e-3): bad.append((s,round(b/se,4),t,got.round(4).tolist(),np.round(own,4).tolist()))
print(n,"fits",len(bad),"wrong of",3*n); print(*bad[:12],sep="\n")
