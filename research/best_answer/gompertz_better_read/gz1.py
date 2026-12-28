# fits of Gompertz regressions in windows / inspected / held, and additive hazards. Seeds 0.. fixed first.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
part,kind,out=int(sys.argv[1]),sys.argv[2],sys.argv[3]; o={}
def data(s):
    r=np.random.default_rng([94,s]); n=int(r.choice([8,12,20,60])); Z=np.round(r.normal(size=(n,2 if s%3==0 else 1)),2); far=s%4==1; k=10**r.uniform(-2,4)
    life=k*np.exp(-.5*Z[:,0])*r.weibull(r.choice([.7,1.,1.6]),n)+1e-3*k; d={}; m=s%5
    if m==0: tl=life*r.uniform(0,.9,n); tr=np.full(n,life.max()*1.02); x=life; c=np.where(r.random(n)<.2,-1,0); d=dict(tl=tl,tr=tr,c=c)
    if m==1: x=life; d=dict(c=r.choice([1,-1],n))
    if m==2: x=life; d=dict(c=(r.random(n)<.3).astype(int),tl=life*r.uniform(0,.6,n))
    if m==3: x=np.c_[life,life*r.uniform(1,1.6,n)]; tr=np.full(n,x.max()*1.1); d=dict(tr=tr)
    if m==4: x=life; d=dict(tr=life*r.uniform(1.01,4,n))
    if far: Z=Z*20+300
    f={"coef_0":.3 if far or s%2 else -.4} if s%7 in(0,3) or m==1 else None
    return x,Z,d,f
for s in range(part*1000,part*1000+int(sys.argv[4])):
    x,Z,d,f=data(s)
    for nm,F in(dict(PH=sp.PH(sp.Gompertz),AFT=sp.AFT(sp.Gompertz),PO=sp.PO(sp.Gompertz)) if kind=="G" else dict(AHG=sp.AH(sp.Gompertz),AHW=sp.AH(sp.Weibull),AHE=sp.AH(sp.Exponential))).items():
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: q=F.fit(x,Z=Z,fixed=f,**d); v=(float(q.neg_ll()),str(q.maximum),np.asarray(q.params).tolist(),[str(z.message)[:160] for z in w])
            except Exception as e: v=repr(e)[:160]
        o[s,nm]=(v,time.time()-t)
    pickle.dump(o,open(out,"wb"))
