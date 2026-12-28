import re,sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); sys.path.insert(0,"mp"); from shp import exact; nm="ExpoWeibull"; D=sp.ExpoWeibull; inf=np.inf
l=[s for s in open("mp/lvl5.out") if s.startswith("  rows ")][0]; lo,hi,m=[np.array(eval("["+q+"]")) for q in re.findall(r"\[(.*?)\]",l)]; m=m.astype(int)
each=lambda p:np.array([exact(nm,p,lo[i:i+1],hi[i:i+1],[1]) for i in range(len(lo))]); r=np.random.default_rng(2)
def two(n):
    M=D.fit(xl=lo,xr=hi,n=n,solve=True); o=sorted([q.params for q in M.solution.optima],key=lambda p:p[2]); return M,o
M,o=two(m); P=each(o[-1])-each(o[0]); v=float(P@m); print("larger mu less smaller",v,o); top=abs(exact(nm,o[0],lo,hi,m)); A=np.arange(-3000,3001); c=m
for it in range(12):
    w0=float(P@c); got=None
    for _ in range(20000):
        i,j=r.choice(len(lo),2,replace=False); w=w0+A*P[i]; B=np.round((-.5e-9*top-w)/P[j]); z=w+B*P[j]; q=np.flatnonzero((z>-.7e-9*top)&(z<-.3e-9*top)&(abs(B)<1500)&(abs(A)<1500))
        if len(q): x=q[np.argmin(abs(A[q])+abs(B[q]))]; got=c.copy(); got[i]+=A[x]; got[j]+=int(B[x]); break
    if got is None or (got<1).any(): print("no counts"); break
    c=got; M,o=two(c); ex=[exact(nm,p,lo,hi,c) for p in o]; d=ex[-1]-ex[0]; print(it,"larger mu less smaller, exact",d,"limit",1e-9*top,"fit mu",M.params[2],M.maximum,M.maximum_gap,flush=True)
    if len(o)>1 and -1e-9*top<d<-2e-6:
        print("SHOWN: fit",M.params.tolist(),"is",M.maximum,"within",M.maximum_gap,"value",repr(exact(nm,M.params,lo,hi,c)),"better:",o[0].tolist(),repr(ex[0]),"n",c.tolist(),"says of the others",[q.below_best for q in M.solution.optima]); S=D.fit(xl=lo,xr=hi,n=c); print("plain",S.maximum,S.params.tolist(),repr(exact(nm,S.params,lo,hi,c)),S.maximum_check().status); break
    P=each(o[-1])-each(o[0])
