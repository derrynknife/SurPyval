"""The new sentence: does one age, moving with the covariates, lie in every range?  By a linear program; with and
without windows; PH/AFT/life.  FIRST LAST"""
import sys,warnings,numpy as np,surpyval as sp; from collections import Counter; from scipy.optimize import linprog
warnings.simplefilter("ignore"); np.seterr(all="ignore"); C=Counter(); bad=[]
F=[("PH",sp.WeibullPH.fit),("AFT",sp.LogNormalAFT.fit),("LifeP",sp.AcceleratedLife(sp.Weibull,sp.life_models.Power).fit),("LifeE",sp.AcceleratedLife(sp.LogNormal,sp.life_models.Exponential).fit)]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2407]); n=int(r.integers(3,8)); z=r.choice([1.,2.,3.],n); w=s%4
    lo=np.round(np.exp(r.normal(1+.4*z,.35)),1)+.1; hi=np.round(lo*(1+r.uniform(.1,1.2,n)),1)+.1; c=np.where(r.random(n)<.2,-1,2); k={}
    if w in(1,3): tl=np.where(r.random(n)<.6,lo,np.round(lo*r.uniform(0,.95,n),1)); tl=np.where((c==-1),np.round(hi*r.uniform(0,.9,n),1),tl); k["tl"]=tl
    if w in(2,3): k["tr"]=np.where(r.random(n)<.5,hi,np.where(r.random(n)<.5,np.round(hi*1.5,1),np.inf))
    x=np.c_[np.where(c==-1,hi,lo),hi]
    for name,f in F:
        own=k.get("tl",np.zeros(n))>=lo; R=np.log(hi)+np.where((k.get("tr",np.full(n,np.inf))<=hi),np.inf,0)
        try: f(x=x,c=c,Z=z[:,None],**k); C[name,w,"fitted"]+=1; continue
        except Exception as e: m=str(e); t=type(e).__name__
        if "still running, so" in m or "from those still running" in m: bad.append((s,name,"old words",m[:150]))
        if "one age, moving with" in m: C["clause",w,"counting a range as open" in m]+=1
        if "every failure can have been at one age" in m:
            lw=np.where(own,-np.inf,np.where(c==-1,-np.inf,lo)); up=np.where(np.isfinite(R),hi,np.inf); C["OLDER one age",w,"counting a range as open" in m,"open reading true",bool(lw.max()<=up.min()+1e-9),"plain reading true",bool(np.where(c==-1,-np.inf,lo).max()<=hi.min()+1e-9)]+=1
        if "one age, moving with" not in m: C[name,w,t,m[18:70]]+=1; continue
        g=1/z if name=="LifeE" else (np.log(z) if name=="LifeP" else z); A=np.c_[np.ones(n),g]
        own=k.get("tl",np.zeros(n))>=lo; L=np.where((c==-1),-np.inf,np.log(lo)); R=np.log(hi)+np.where((k.get("tr",np.full(n,np.inf))<=hi),np.inf,0); L2=np.where(own,-np.inf,L); q2=np.isfinite(L2); u2=np.isfinite(R); wide=linprog([0,0],A_ub=np.r_[A[u2],-A[q2]],b_ub=np.r_[R[u2],-L2[q2]]+1e-9,bounds=[(None,None)]*2).status==0; C["with a range open where its window ends too",wide]+=1; q=np.isfinite(L); o=linprog([0,0],A_ub=np.r_[A,-A[q]],b_ub=np.r_[np.log(hi),-L[q]]+1e-9,bounds=[(None,None)]*2); ok=o.status==0
        C[name,w,"ONE AGE",ok]+=1
        if not ok: bad.append((s,name,c.tolist(),x.tolist(),z.tolist(),{a:b.tolist() for a,b in k.items()},m[:230]))
print(*sorted(map(str,C.items())),sep="\n"); print(len(bad)); print(*bad[:5],sep="\n")
