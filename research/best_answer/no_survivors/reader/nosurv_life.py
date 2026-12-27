"""As nosurv.py, two covariates of any kind and the life models too, judged by a linear program: is there a
direction of the covariates that leaves every row with a known running age where it is and shortens others?"""
import sys,re,warnings,numpy as np,surpyval as sp; from collections import Counter; from scipy.optimize import linprog
warnings.simplefilter("ignore"); np.seterr(all="ignore"); C=Counter(); bad=[]; other={}
def truth(Z,low):
    A=np.c_[np.ones(len(Z)),Z]
    if low.all(): return False
    o=linprog(A[~low].sum(0),A_ub=A[~low],b_ub=np.zeros((~low).sum()),A_eq=A[low] if low.any() else None,b_eq=np.zeros(low.sum()) if low.any() else None,bounds=[(-1,1)]*A.shape[1]); return o.fun<-1e-9
two=lambda D:(lambda k:sp.Distributional(D).fit(**k))
F=[("PH",sp.WeibullPH.fit),("PHfix",lambda **k:sp.WeibullPH.fit(**k,fixed={"beta":2.})),("AFT",sp.LogNormalAFT.fit),("Dist W",sp.Distributional(sp.Weibull).fit),("Dist LN",sp.Distributional(sp.LogNormal).fit),("Dist N",sp.Distributional(sp.Normal).fit)]
L=["Power","Linear","Exponential","InversePower","Eyring"]; F=[("life "+n,sp.AcceleratedLife(D,getattr(sp.life_models,n)).fit) for n in L if hasattr(sp.life_models,n) for D in (sp.Weibull,sp.LogNormal)]; print(len(F))
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2403]); n=int(r.integers(5,10)); p=1; Z=np.where(r.random((n,p))<.7,r.integers(0,3,(n,p)),r.random((n,p)).round(1))+1.
    c=r.choice([-1,0,2],n,p=[(.5,.3,.2),(.2,.2,.6),(.4,0,.6)][s%3]); lo=r.choice([1.,2,3,4,5,6],n); hi=lo+r.choice([1.,2,3,5],n)
    if s%5==0: g=Z[:,0]>1; c[g]=2; lo[g]=2; hi[g]=5       # one group that one age explains, all known running at 2
    x=np.c_[np.where(c==-1,hi,lo),np.where(c==0,lo,hi)]; low=c!=-1; T=truth(Z,low); k=dict(x=x,c=c,Z=Z)
    for name,f in F:

        try: f(**k); C[name," fitted"]+=1; continue
        except Exception as e: m=str(e); t=type(e).__name__
        if t!="NoFiniteMaximumError": C[t,m[:60]]+=1; continue
        if re.search("still running,|separates the|survivors",m) : bad.append((s,name,"names running units",m[:200]))
        if "every unit of a group was found failed" in m:
            C[name,"reason",T]+=1
            if not T: bad.append((s,name,c.tolist(),x.tolist(),Z.tolist(),m[:330]))
        else: w=re.sub(r"[\d.]+|'[^']*'","#",m)[:90]; other[w]=other.get(w,0)+1
print(*sorted(map(str,C.items())),sep="\n"); print("untrue or odd",len(bad),Counter((b[2] if isinstance(b[2],str) else "UNTRUE") for b in bad)); print(*[b for b in bad if not isinstance(b[2],str)][:4],sep="\n"); print(*[b for b in bad if isinstance(b[2],str)][:3],sep="\n"); print(*sorted(other.items(),key=lambda t:-t[1])[:12],sep="\n")
