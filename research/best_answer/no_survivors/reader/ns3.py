import warnings,re,numpy as np,surpyval as sp
def say(t,f,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(**k); print(t,m.maximum,[str(x.message)[:420] for x in w])
        except Exception as e: print(t,type(e).__name__,str(e)[:520])
g=np.repeat([0.,1.],2)[:,None]
say("four ranges",sp.WeibullPH.fit,x=[[1,3],[2,5],[4,7],[6,9]],Z=g)
say("four ranges AFT",sp.LogNormalAFT.fit,x=[[1,3],[2,5],[4,7],[6,9]],Z=g)
print([n for n in dir(sp) if re.search("Arrhenius|Power|Eyring",n)][:12])
for n in ("Arrhenius","Power","InversePower"):
    for mk in (lambda n:getattr(sp,"Weibull"+n),lambda n:getattr(sp,n+"Weibull"),lambda n:sp.AL(sp.Weibull,getattr(sp,n)),lambda n:sp.AcceleratedLife(sp.Weibull,getattr(sp,n))):
        try: F=mk(n)
        except Exception as e: continue
        say("life "+n,F.fit,x=[[0,1],[0,2],[0,3],[4,5],[6,7],[7,9]],Z=np.repeat([300.,400],3)[:,None]); break
idle=np.array([3,40,11,90,25,60,7,130]); ran=np.array([5,9,7,12,8,6,10,11])
for off in (0.,5.,50.):
  for F in (sp.WeibullAFT,sp.LogNormalAFT,sp.LogLogisticAFT):
    say(f"tvc {off}",F.fit_tvc,i=np.repeat(np.arange(8),2),xl=np.c_[0*idle,idle].ravel(),xr=np.c_[idle,idle+ran].ravel(),c=np.tile([1,0],8),Z=np.tile([1.,0.],8)[:,None]+off)
