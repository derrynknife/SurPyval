"""Data that a theorem about ours refuses: our own classes (words), and a user's class (time, warnings, claims)."""
import sys,json,time,copy,warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression import AdditiveHazardsFitter
class Mine(AdditiveHazardsFitter):
    __module__="mine"
    def hf(self,x,Z,*p): return super().hf(x,Z,*p)+.02*x
    def Hf(self,x,Z,*p): return super().Hf(x,Z,*p)+.01*x**2
class Same(AdditiveHazardsFitter): __module__="mine"
LAWS=("Weibull","LogNormal","LogLogistic","Gamma","Normal","Gumbel","Logistic","Gompertz","Exponential","Rayleigh","Beta","Uniform","ExpoWeibull","GeneralizedGamma","InverseGaussian","Gumbel","BirnbaumSaunders")
r=np.random.default_rng(20461237); Q=np.array([[0.],[1],[0],[1]]); n=14; X=np.round(6*r.weibull(1.5,n)+.1,2); Y=np.round(r.normal(size=(n,1)),2); C=(r.random(n)<.3).astype(int); end=X.max()
D={"one age":dict(x=[5.]*4,Z=Q),"end":dict(x=[5.,5,8,8],Z=Q,c=[1,1,0,0]),"none failed":dict(x=[5.,6,7,8],Z=Q,c=[1]*4),"last alone":dict(x=X,Z=Y,c=np.where(X==end,0,1)),
 "ridge":dict(x=[4.,7,9,12],Z=[[1.],[1],[1],[0]]),"ordinary":dict(x=X,Z=Y,c=C),"found failed":dict(x=[5.,5,5,5],Z=Q,c=[-1,-1,1,-1]),"range":dict(x=[[4.,6],[4,6],[4,6],[4,6]],Z=Q,c=[2]*4),"all by 5":dict(x=[5.,5,6,7],Z=Q,c=[-1]*4),
 "late one age":dict(x=[5.]*4,Z=Q,tl=[1.,2,1,2]),"list Z":dict(x=[5.]*4,Z=[0.,1,0,1]),"two ages, two covariates":dict(x=[5.]*6,Z=np.round(r.normal(size=(6,2)),2)),"n":dict(x=[5.,8],Z=[[0.],[1]],n=[3,4],c=[0,1]),
 "text":dict(x=["a","b"],Z=[[0.],[1]]),"empty":dict(x=[],Z=np.empty((0,1))),"nan":dict(x=[np.nan,2,3],Z=[[0.],[1],[2]]),"lengths":dict(x=[1.,2,3],Z=[[0.],[1]]),"inf":dict(x=[np.inf,2,3],Z=[[0.],[1],[2]])}
out=[]
def one(who,law,d,k,f,extra=""):
    if law in("Beta","Uniform") and d not in("text","empty","nan","lengths","inf"): k={**k,"x":np.asarray(k["x"])/ (np.nanmax(k["x"])*1.1 if d!="x" else 1),**({"tl":np.asarray(k["tl"])/20} if "tl" in k else {})}
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f.fit(**k); s=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
            claim=None
            if who!="ours": q=m.maximum_check(); claim=[m.maximum_exists,m.maximum_gap,q.status,q.theorem]
        except Exception as e: s=[type(e).__name__,None,str(e)]; claim=None
    out.append([who,law,d,extra,*s,sorted(str(v.message) for v in w),claim,time.time()-t])
    print(who,law,d,extra,s[0],round(out[-1][-1],1),flush=True)
for law in sys.argv[3:]:
    L=getattr(sp,law)
    for d,k in D.items():
        try: F=sp.AH(L)
        except Exception as e: continue
        one("ours",law,d,k,F)
        if sys.argv[2]=="all":
            one("mine",law,d,k,Mine("Mine",L))
            if d in("one age","end"): 
                one("mine",law,d,{**k,"init":[*sp.__dict__[law].fit([3.,5,7] if law not in("Beta","Uniform") else [.3,.5,.7]).params,0.]},Mine("Mine",L),"init") if law not in("GeneralizedGamma","ExpoWeibull") else None; one("mine",law,d,{**k,"fixed":{"coef_0":0.}},Mine("Mine",L),"fixed"); one("same",law,d,k,Same("Same",L)); one("mine",law,d,{**k,"center":True},Mine("Mine",L),"center")
    json.dump(out,open(sys.argv[1].replace(".json",f"_{law}.json"),"w")); out=[]
