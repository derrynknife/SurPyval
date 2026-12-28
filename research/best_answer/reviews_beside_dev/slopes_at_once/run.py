"""Likelihood-ratio bounds on random small samples of every kind: run.py OUT PART OF N"""
import sys,json,time,warnings,threading,numpy as np,surpyval as sp
out,P,Q,N=open(sys.argv[1],'w'),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); INF=np.inf
FAM="Beta BirnbaumSaunders ExpoWeibull Exponential Gamma Gompertz Gumbel GumbelLEV InverseGaussian LogLogistic LogNormal Logistic Normal Rayleigh Weibull".split()
class Mine(type(sp.Weibull)): pass
class MineG(type(sp.Gamma)):
    def log_sf(self,x,*p): return super().log_sf(x,*p)
MY={}
for C,b in ((Mine,sp.Weibull),(MineG,sp.Gamma)): m=C.__new__(C); m.__dict__.update(b.__dict__); MY[C.__name__]=m
def one(j):
    r=np.random.default_rng([281228,97,j]); nm=(FAM+["Mine","MineG"])[j%17]; D=MY.get(nm) or getattr(sp,nm); m=int(r.choice([3,4,5,6,12,40])); kind=str(r.choice(["x","xr","w","xl","tl0","tl","xi","tr","off","lfp","reg","aft"],p=[.08,.14,.12,.08,.1,.1,.08,.06,.08,.06,.05,.05]))
    x=5*r.weibull(1.7,m)+.05
    if nm=="Beta": x=r.beta(2,3,m)
    if nm in("Normal","Logistic","Gumbel","GumbelLEV"): x=x-5
    if r.uniform()<.25 and nm!="Beta": x=np.round(x,0)+(.5 if nm in("Beta",) else 1)
    kw={}; c=np.zeros(m,int)
    if kind!="x": c[r.uniform(size=m)<.3]=1; c[0]=0
    if kind=="w": kw["n"]=r.integers(1,30,m)*int(r.choice([1,1000]))
    if kind=="xl": c[r.uniform(size=m)>.8]=-1; c[0]=0
    if kind=="tl0": kw["tl"]=np.zeros(m) if nm not in("Normal","Logistic","Gumbel","GumbelLEV") else np.full(m,-20.)
    if kind=="tl": kw["tl"]=np.where(r.uniform(size=m)<.6,x-abs(x)*r.uniform(.1,.9,m),0. if nm not in("Normal","Logistic","Gumbel","GumbelLEV") else -INF)
    if kind=="tr": kw["tr"]=np.where(c==0,x+(1-x)*.5 if nm=="Beta" else x+abs(x)*r.uniform(.5,3,m),INF)
    if kind=="off": kw["offset"]=True; x=x+3
    if kind=="lfp": kw["lfp"]=True; x=np.r_[x,np.full(max(m//2,2),x.max()+(.02 if nm=="Beta" else 9))]; c=np.r_[c,np.ones(max(m//2,2),int)]
    al=float(r.choice([.05,.2,.01,.5])); reg=kind in("reg","aft"); bd=str(r.choice(["two-sided","lower","upper"])); z=r.normal(size=(len(x),1))
    if kind=="xi":
        lo,hi=x.copy(),x.copy(); q=r.uniform(size=m)<.4; lo[q]*=.9; hi[q]=hi[q]*1.1 if nm!="Beta" else (hi[q]+1)/2; lo,hi=np.minimum(lo,hi),np.maximum(lo,hi); f=lambda:D.fit(xl=lo,xr=hi)
    elif reg: f=lambda:(sp.PH if kind=="reg" else sp.AFT)(D).fit(x,z,c=c)
    else: f=lambda:D.fit(x,c,**kw)
    R=dict(j=j,nm=nm,m=m,kind=kind)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); t0=time.process_time()
        try: M=f()
        except Exception as e: R["fit"]=type(e).__name__+str(e)[:80]; return R
        R["p"]=np.asarray(M.params,float).tolist(); t=float(np.median(x)); v={}
        names=list(getattr(M,"parameter_names",None) or D.parameter_names)
        for k in names+["sf","hf","q"]:
            t1=time.process_time()
            try:
                if k in("sf","hf"): a=M.cb([t,t*1.3 if nm!="Beta" else (1+t)/2],*(([[.3]],) if reg else ()),on=k,alpha_ci=al,bound=bd,method="lr")
                elif k=="q": a=M.quantile_cb(.2,*(([[.3]],) if reg else ()),alpha_ci=al,bound=bd,method="lr")
                else: a=M.param_cb(k,alpha_ci=al,bound=bd,method="lr")
                a=np.asarray(a,float).ravel().tolist()
            except Exception as e: a=type(e).__name__+str(e)[:100]
            v[k]=a; R.setdefault("t",{})[k]=round(time.process_time()-t1,2)
        R["v"]=v
    R["w"]=sorted({str(q.message)[:260] for q in W}); return R
if __name__=="__main__":
    for j in range(P,N,Q): print(json.dumps(one(j)),file=out,flush=True)
