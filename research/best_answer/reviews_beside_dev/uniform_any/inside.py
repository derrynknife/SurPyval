"""A Uniform inside other models on censored rows, and ages far from 0"""
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); U=sp.Uniform
import inspect,surpyval.recurrent as rec, surpyval.multistate as ms, surpyval.degradation as dg, surpyval.multivariate as mv
def say(n,f):
    try: v=f(); v=str(getattr(v,"params",v)).replace("\n"," ")[:150]
    except Exception as e: v="!"+type(e).__name__+": "+str(e)[:150]
    print("%-18s"%n,v,flush=True)
r=np.random.default_rng(1); x=np.r_[r.uniform(1,9,20)]; c=(r.uniform(size=20)<.3).astype(int); s=np.repeat([1.,2.,3.,4.],5)

say("ALT",lambda:sp.AcceleratedLife(U,sp.Power).fit(x,s,c=c) if hasattr(sp,"AcceleratedLife") else dir(sp).__len__())
for k in ("AL","AFT","PH","PO","AH","CompetingRisksAFT","FrailtyPH","Frailty","WeibullFrailty","SharedFrailty","TimeVaryingPH","ParametricCure","MixtureCure","PromotionTimeCure","StratifiedPH","LevelledStress","Joint","JointPH","Bayes","PiecewiseExponential"):
    if hasattr(sp,k):
        g=getattr(sp,k); say(k,lambda:g(U).fit(x,s[:,None],c=c)); 
e=np.where(c==0,np.where(r.uniform(size=20)<.5,"a","b"),None)
for k in ("ParametricCompetingRisks","CompetingRisks"):
    if hasattr(sp,k): say(k,lambda:getattr(sp,k).fit(x,e=e,c=c,dist=U)); say(k+" 2",lambda:getattr(sp,k).fit(x,e=e,dist=U))
for k in dir(ms):
    if "Param" in k and hasattr(getattr(ms,k),"fit"): say(k,lambda:getattr(ms,k).fit(np.arange(10),[0]*10,[1]*7+[None]*3,np.zeros(10),x[:10],dist=U))
say("mix fits",lambda:sp.MixtureModel(dist=U,m=2).fit(x,c)); say("mix lists",lambda:sp.MixtureModel(dists=[U,sp.Weibull]).fit(x,c))
t=np.tile(np.arange(1.,6),6); i=np.repeat(np.arange(6),5); b=np.repeat(r.uniform(1,2,6),5); say("degr",lambda:dg.DegradationAnalysis.fit(t,b*t,i,threshold=20.,distribution=U)); say("degr c",lambda:dg.DegradationAnalysis.fit(t,b*t*(1+0*i),i,threshold=[20.]*1 and 20.,distribution=U))
C=[k for k in dir(sp)+dir(mv) if "opula" in k or k in("Clayton","Gumbel2","Frank","Gaussian")]
for k in ("Clayton","Frank"):
    g=getattr(sp,k,None) or getattr(mv,k,None)
    if g is not None: say(k,lambda:g.fit(np.c_[x[:10],x[10:]],c=np.c_[c[:10],c[10:]],margins=[U,U])); say(k+" b",lambda:g.fit(np.c_[x[:10],x[10:]],c=np.c_[c[:10],c[10:]],marginals=[U,U]))
for k in ("SeriesSystem","Series","Royston","RenewalProcess"): pass
for k in dir(rec):
    g=getattr(rec,k)
    if hasattr(g,"fit") and "Renew" in k: say(k,lambda:g.fit(x[:8],np.repeat([1,2],4),c=[0,0,0,1,0,0,0,1],dist=U))
for k in ("Parallel","step_stress","StepStress","WeibullTree"): pass
say("seed",lambda:sp.Beta4.fit(x,c) if hasattr(sp,"Beta4") else "-"); say("rounded",lambda:U.fit(np.round(x),c))
def rel(k):
    X=np.array([3.,5,9,12,7]); g=float(k); return U.fit(g+X,[0,0,0,1,-1]).params-g
for k in (1e8,1e10,1e11,1e12,1e13,1e14,1e15): say("far %g"%k,lambda:rel(k)); say("far, failures",lambda:U.fit(k+np.array([3.,5,9,12])).params-k)
