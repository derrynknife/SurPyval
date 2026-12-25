# Step 1: the Normal, no truncation. Every dataset of up to 4 rows on a grid of ages, every censoring type.
# Rule (worked out by hand): a = 1/sigma, b = -mu/sigma. The Normal can only run off in two ways that keep L up:
#   sigma -> 0  : everything fails at one age c.  Possible iff one age lies in every row's range.
#   sigma -> inf: the same chance of failure at every age. Kills exact and interval rows; so only if all rows are left/right censored.
import sys, itertools, warnings, time, numpy as np
from fractions import Fraction as F
from scipy.special import log_ndtr
warnings.simplefilter("ignore"); inf=float("inf")
ages={"even":[1,2,3],"uneven":[1,2,5,6]}[sys.argv[1]]; part,parts=int(sys.argv[2]),int(sys.argv[3])
types=[(x,x) for x in ages]+[(x,inf) for x in ages]+[(-inf,x) for x in ages]+list(itertools.combinations(ages,2))
def rule(rows):
    if max(r[0] for r in rows)<=min(r[1] for r in rows): return False,"one age explains every row"
    if all(r[0]==-inf or r[1]==inf for r in rows):
        f=[r[1] for r in rows if r[0]==-inf]; w=[r[0] for r in rows if r[1]==inf]
        if F(sum(f),len(f))<=F(sum(w),len(w)): return False,"failed units not older than working ones"
    return True,"maximum"
A=np.geomspace(1e-3,1e3,73)
def ldiff(u,v): # log(Phi(v)-Phi(u)), u<v, from the side where it is accurate
    s=np.where(u>0,-1,1); lo=np.where(s>0,u,-v); hi=np.where(s>0,v,-u)
    x,y=log_ndtr(hi),log_ndtr(lo)
    return x+np.log(-np.expm1(np.minimum(y-x,-1e-300)))
def L(rows,a,mu):
    t=np.zeros(np.broadcast(a,mu).shape)
    for p,q in rows:
        if p==q: t=t+np.log(a)-.5*(a*(p-mu))**2-.918938533204672742
        elif q==inf: t=t+log_ndtr(-a*(p-mu))
        elif p==-inf: t=t+log_ndtr(a*(q-mu))
        else: t=t+ldiff(a*(p-mu),a*(q-mu))
    return t
G=(5**.5-1)/2
def prof(rows):  # best over mu for each a: L is concave in b=-a*mu, hence unimodal in mu at fixed a
    lo=ages[0]-9/A-3; hi=ages[-1]+9/A+3; lo=lo.copy(); hi=hi.copy()
    c=hi-G*(hi-lo); d=lo+G*(hi-lo); fc,fd=L(rows,A,c),L(rows,A,d)
    for _ in range(75):
        m=fc>fd
        hi=np.where(m,d,hi); lo=np.where(m,lo,c)
        c2=hi-G*(hi-lo); d2=lo+G*(hi-lo); c,d=c2,d2; fc,fd=L(rows,A,c),L(rows,A,d)
    return np.maximum(fc,fd)
out=dict(n=0,maximum=0,none=0,differ=0); why={}; t0=time.time(); bad=[]
import surpyval as sp
sv={}
for k in (1,2,3,4):
    for j,rows in enumerate(itertools.combinations_with_replacement(types,k)):
        if j%parts!=part: continue
        ok,w=rule(rows); v=prof(rows); i=int(np.nanargmax(v))
        mine=0<i<len(A)-1 and v[i]>v[0]+1e-9 and v[i]>v[-1]+1e-9
        out["n"]+=1; out["maximum" if ok else "none"]+=1; why[w]=why.get(w,0)+1
        if mine!=ok: out["differ"]+=1; bad.append((rows,ok,w,i,v[[0,i,-1]]))
        if k<=3:
            try: s=sp.Normal.fit(xl=[r[0] for r in rows],xr=[r[1] for r in rows]).maximum
            except Exception as e: s="refused" if "Maximum" in type(e).__name__ else type(e).__name__
            sv[(ok,s)]=sv.get((ok,s),0)+1
print(sys.argv[1:],out,why,sv,"%.0fs"%(time.time()-t0)); print(bad[:4])
