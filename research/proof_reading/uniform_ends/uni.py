"""The Uniform's exact ends beside this script's own likelihood, searched by
grids of a, b and the share. PART SECONDS; seeds 20261228, 2523, PART."""
import sys,time,warnings,collections,numpy as np,surpyval as sp
part,secs=int(sys.argv[1]),float(sys.argv[2]); rng=np.random.default_rng([20261228,2523,part]); I=np.inf; print(sp.__file__)
def ll(x,c,W,tl,tr,a,b,p):
    """a, b, p broadcast"""
    a,b,p=(np.asarray(q,float)[...,None] for q in(a,b,p))
    F=lambda t: np.where(t<=a,0.,np.where(t>=b,1.,(np.clip(t,a,b)-a)/(b-a)))
    with np.errstate(all="ignore"):
        S0=1-p*F(tl); mass=np.where(np.isfinite(tr),p*(F(tr)-F(tl)),S0)
        num=np.where(c==0,np.where((x>=a)&(x<=b),p/(b-a),0.),np.where(np.isfinite(tr),p*(F(tr)-F(x)),1-p*F(x)))
        v=np.log(num)-np.log(mass); v=np.where((num>0)&(mass>0),v,-I)
        return np.sum(W*v,-1)
cnt=collections.Counter(); bad=[]; k=0; end=time.time()+secs; tm=[]
while time.time()<end:
    k+=1; m=int(rng.integers(1,9)); u=float(rng.choice([1,1,1e-6,1e6])); x=rng.random(m)*8+1; 
    if rng.random()<.4: x=np.maximum(np.round(x),1.)
    lfp=rng.random()<.65; c=(rng.random(m)<.45)*1 if lfp else np.zeros(m,int); x=np.where((c==1)&(rng.random(m)<.4),x+rng.choice([0,3,8]),x)
    tl=np.full(m,-I); tr=np.full(m,I)
    if rng.random()<.45: tl=np.where(rng.random(m)<.6,np.round(x-rng.exponential(2,m)-.01,3),tl)
    if rng.random()<.35: tr=np.where((c==0)&(rng.random(m)<.6),np.round(x+rng.exponential(2,m)+.01,3),tr)
    n=rng.integers(1,4,m)*int(rng.choice([1,1,50])); w=None
    if rng.random()<.6: w=np.exp(rng.normal(0,rng.choice([.5,3]),m)) if rng.random()<.8 else np.full(m,2.)
    fx={}; f=x[c==0]
    if f.size and rng.random()<.45:
        if rng.random()<.6: fx["a"]=float(rng.choice([f.min(),f.min()-1,f.min()-1e-9,f.min()+.3]))*u
        if rng.random()<.5: fx["b"]=float(rng.choice([f.max(),f.max()+2,f.max()+1e-9,f.max()-.3]))*u
        if len(fx)==2 and not lfp: fx.pop("b")
    x,tl,tr=x*u,tl*u,tr*u; kw=dict(c=c,n=n,tl=tl,tr=tr,lfp=lfp); 
    if w is not None: kw["w"]=w
    if fx: kw["fixed"]=dict(fx)
    if not(lfp or fx or w is not None): continue
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always")
        try: M=sp.Uniform.fit(x,**kw)
        except Exception as e: cnt[f"{type(e).__name__} {str(e)[:45]}"]+=1; continue
    tm.append(time.perf_counter()-t); cnt[(M.optimizer,str(M.maximum),"lfp" if lfp else "")]+=1
    if M.optimizer!="closed-form": continue
    W=n*(w if w is not None else 1.); a,b=M.params; p=float(M.lfp_p) if lfp else 1.
    own=float(ll(x,c,W,tl,tr,a,b,p)); sz=max(1.,W.sum())
    if not abs(own+M.neg_ll())<1e-8*sz: bad.append((k,"value",own,-float(M.neg_ll()),x.tolist(),c.tolist(),fx,p)); continue
    if not(a==(fx.get("a",f.min()*u)) and b==fx.get("b",f.max()*u)): bad.append((k,"ends",a,b))
    g=np.r_[0,np.geomspace(1e-7,30,22)]*u; A=np.array([fx["a"]]) if "a" in fx else f.min()*u-g; B=np.array([fx["b"]]) if "b" in fx else f.max()*u+g; q=np.r_[1/(1+np.geomspace(1e-9,1e6,160)),1.] if lfp else np.array([1.])
    aa,bb,qq=np.meshgrid(A,B,q,indexing="ij"); g_=ll(x,c,W,tl,tr,aa,bb,qq); h=float(np.nanmax(g_)); 
    # finer in the share at the ends
    if lfp: h=max(h,float(np.nanmax(ll(x,c,W,tl,tr,np.full(20001,a),np.full(20001,b),1/(1+np.r_[0,np.geomspace(1e-12,1e8,20000)])))))
    if h>own+1e-8*sz: bad.append((k,"higher elsewhere",str(M.maximum),h-own,x.tolist(),c.tolist(),W.tolist(),tl.tolist(),tr.tolist(),fx,p,[str(z.message)[:50] for z in Q]))
    if M.maximum=="verified" and (np.isfinite(tr).any() or (np.maximum(tl,a)>a).any()) and lfp: bad.append((k,"proven with windows"))
print(k,"time",np.median(tm)); [print("  ",*z) for z in sorted(cnt.items(),key=str)]; print(len(bad),collections.Counter(z[1] for z in bad)); [print(str(z)[:600]) for z in bad[:8]]
