"""The same pairs with a life censored inside its window, written as such and as the interval; and three series; margins of many kinds."""
import numpy as np,surpyval as sp,warnings,time; from surpyval.multivariate import *; from surpyval.multivariate import Clayton,Gumbel,Frank,Joe,Gaussian,StudentT,CopulaRegression
SZ=[]; inf=np.inf; bad=n=0; fam=[Clayton,Gumbel,Frank,Joe,Gaussian,StudentT,Clayton.rotated(180)]
MG=[("Weibull",{}),("LogNormal",{}),("Normal",{}),("Gompertz",{}),("Weibull offset",{"offset":True}),("KM","np")]
for i in range(84):
    r=np.random.default_rng([20462110,i]); f=fam[i%7]; D=2; N=30; g=r.gamma(1,1,(N,1)); u=(1+r.exponential(size=(N,2))/g)**-1.; x=np.c_[5*(-np.log(u[:,0]))**.6,6*(-np.log(u[:,1]))**.7]+.3; c=np.zeros((N,2),int); t=np.full((N,2,2),[-inf,inf]); q=r.random((N,2)); a=q<.2; b=(q>.2)&(q<.4); z=(q>.4)&(q<.5); c[a]=-1; t[a,0]=x[a]*r.uniform(.3,.95,a.sum()); c[b]=1; t[b,1]=x[b]*r.uniform(1.05,3,b.sum()); t[z,0]=x[z]*.5
    xl,xr=x.copy(),x.copy(); c2=c.copy(); xl[a]=t[a,0]; xr[b]=t[b,1]; c2[a|b]=2; k=i//7%6; nm,op=MG[k]; how=["MLE","IFM"][i%2]; kw=dict(how=how)
    if k<4: kw["margins"]=[getattr(sp,nm)]*2
    elif k==4: kw["margins"]=[sp.Weibull.fit(np.maximum(x[:,d],.31),offset=True) for d in (0,1)]
    else: kw["margins"]=[sp.KaplanMeier.fit(x[:,d]) for d in (0,1)]; kw["how"]="IFM"
    res=[]
    for A in (dict(c=c),dict(c=c2,xl=xl,xr=xr)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=f.fit(x,t=t,**A,**kw); res.append((m.maximum,float(m.neg_ll()),np.round(np.ravel(m.params),9).tolist(),len(w)))
            except Exception as e: res.append((type(e).__name__,str(e)[:110]))
    n+=1
    if len(res[0])==4==len(res[1]): SZ.append((abs(res[0][1]-res[1][1]),i,nm,how,res[0][0],res[1][0]))
    else: print("raised",i,getattr(f,"name",f),nm,how,res)
    if False:
        bad+=1; print(i,getattr(f,"name",f),nm,how,res) if bad<9 else None
print(n,"largest differences of neg_ll",sorted(SZ)[-5:],"labels differ",[q for q in SZ if q[4]!=q[5]]); raise SystemExit
# rows at the edge
W=sp.Weibull.from_params([1.,1.]); X=np.array([[1.,2.],[.8,.85],[.5,.9],[1.4,1.1]])
for nm,code,tt in (("right censored at its right end",1,(-inf,2.)),("left censored at its entry",-1,(2.,inf))):
    c=np.zeros((4,2),int); c[0,1]=code; t=np.full((4,2,2),[-inf,inf]); t[0,1]=tt
    try: m=Clayton.fit(X,c=c,t=t,margins=[W,W]); print(nm,m.maximum,m.params,m.neg_ll())
    except Exception as e: print(nm,type(e).__name__,str(e)[:170])
    try: m=sp.Weibull.fit(X[:,1],c=c[:,1],tl=np.where(np.isfinite(t[:,1,0]),t[:,1,0],0),tr=t[:,1,1]); print("  one life:",m.params,m.neg_ll())
    except Exception as e: print("  one life:",type(e).__name__,str(e)[:170])
