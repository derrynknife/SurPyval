from sweep import *
from s5h import *
g=np.random.default_rng(3); n=24
st=np.round(g.uniform(1,3,8),1); rec=[];recB=[]
for k in range(8):
    t=np.sort(np.round(st[k]+g.uniform(.5,20,4),1)); end=24.
    rec+=[(t[1],k,-1,3)]+[(q,k,0,1) for q in t[2:]]+[(end,k,1,1)]; recB+=[((st[k],t[1]),k,2,3)]+[((q,q),k,0,1) for q in t[2:]]+[((end,end),k,1,1)]
def mk(r): return dict(x=np.array([q[0] for q in r],float),i=np.array([q[1] for q in r]),c=np.array([q[2] for q in r]),n=np.array([q[3] for q in r]),tl=np.array([st[q[1]] for q in r]))
A,B=mk(rec),mk(recB); z=(A["i"]%2).astype(float)[:,None]; e=np.array([None if c==1 else "ab"[j%2] for j,c in enumerate(A["c"])],object)
for nm in("ProportionalIntensityHPP","ProportionalIntensityNHPP","ProportionalIntensityRenewal","ProportionalIntensityG1Renewal","ProportionalIntensityARA","AndersenGill","RecurrentCoxFrailty","PrenticeWilliamsPeterson","WeiLinWeissfeld","CauseSpecificNHPP","CauseSpecificProportionalIntensity","CauseSpecificFrailty","JointFrailty","CauseSpecificMCF"):
    f=getattr(sp,nm); kw=dict(e=e) if nm.startswith("Cause") else {}
    if nm not in("CauseSpecificNHPP","CauseSpecificMCF"): kw["Z"]=z
    both(nm,"L",N(lambda d:f.fit(**d,**kw)),A,B)
for nm in("HPP","CrowAMSAA"):
    both(nm+".fit_bayes","L",lambda d:(lambda m:(m,flat(m.param_cri(m.parameter_names[0]) if hasattr(m,"param_cri") else vars(m)),None,None))(getattr(sp,nm).fit_bayes(**d)),A,B)
    both(nm+" bounds","L",lambda d:(lambda m:(m,flat(m.cif_cb([5.,10.])) if hasattr(m,"cif_cb") else flat(m.cb([5.,10.])),None,None))(getattr(sp,nm).fit(**d)),A,B)
    both(nm+" ic","L",lambda d:(lambda m:(m,[m.aic(),m.bic()],None,None))(getattr(sp,nm).fit(**d)),A,B)
