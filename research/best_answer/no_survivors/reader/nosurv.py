"""Refusals on data with no unit still running: is the reason given true?  One yes/no covariate, so the
groups are plain: true if one group has no unit known running at an age above 0.  FIRST LAST"""
import sys,re,warnings,numpy as np,surpyval as sp; from collections import Counter
warnings.simplefilter("ignore"); np.seterr(all="ignore"); C=Counter(); bad=[]; other={}
def fits(r):
    D=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal,sp.Logistic][int(r.integers(5))]
    return [("PH",lambda k:sp.WeibullPH.fit(**k)),("AFT",lambda k:sp.LogNormalAFT.fit(**k)),("AFTw",lambda k:sp.WeibullAFT.fit(**k)),("PO",lambda k:sp.LogLogisticPO.fit(**k)),("AH",lambda k:sp.WeibullAH.fit(**k)),("Dist "+D.name,lambda k:sp.Distributional(D).fit(**k)),("Frailty",lambda k:sp.WeibullFrailty.fit(**k,groups=np.arange(len(k["c"]))//2)),("Power",lambda k:sp.WeibullPower.fit(**{**k,"Z":k["Z"]+1.})),("Expo",lambda k:sp.LogNormalExponential.fit(**{**k,"Z":k["Z"]+1.}))]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2402]); n=int(r.integers(4,9)); z=(np.arange(n)>=n//2).astype(float); kinds=[r.choice([-1,0,2],r.integers(1,4),replace=False) for _ in(0,1)]
    c=np.array([r.choice(kinds[int(v)]) for v in z]); lo=r.choice([1.,2,3,4,5,6],n); hi=lo+r.choice([1.,2,3,5],n); same=r.random()<.3
    if same: lo[:]=2; hi[:]=5
    x=np.c_[np.where(c==-1,hi,lo),np.where(c==2,hi,np.where(c==-1,hi,lo))]; start0=(c==2)&(r.random(n)<.15); x[start0,0]=0
    k=dict(x=x,c=c,Z=z[:,None])
    if r.random()<.15: k["tl"]=np.where(c==-1,0.,x[:,0]*.5)
    low=(c==0)|((c==2)&(x[:,0]>0)); truth=any(not low[z==g].any() for g in(0,1))
    for name,f in fits(r):
        try: f(dict(k)); C[name.split()[0]," fitted"]+=1; continue
        except Exception as e: m=str(e); t=type(e).__name__
        if t!="NoFiniteMaximumError": C[t,m[:50]]+=1; continue
        if "still running" in m.split(". ")[0] or "survivors" in m: bad.append((s,name,"names running units",m[:230]))
        if "every unit of a group was found failed" in m:
            C[name.split()[0],"reason",truth]+=1
            if not truth: bad.append((s,name,c.tolist(),x.tolist(),z.tolist(),m[:330]))
        else: w=re.sub(r"[\d.]+|'[^']*'","#",m)[:90]; other[w]=other.get(w,0)+1
print(*sorted(map(str,C.items())),sep="\n"); print("untrue or odd",len(bad)); print(*bad[:6],sep="\n"); print(*sorted(other.items(),key=lambda t:-t[1])[:12],sep="\n")
