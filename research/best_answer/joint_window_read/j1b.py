import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, time
which=sys.argv[1]
def items(s,n=30,late=False,two=False,w=False):
    g=np.random.default_rng(s); x=np.round(8*g.weibull(1.8,n)+1.5,1); c=np.zeros(n,int); c[::3]=1; c[1::6]=1   # some with tr, some without
    tr=np.where((np.arange(n)%3==0),np.round(1.6*x,1),np.inf); tl=np.where(g.random(n)<.3,np.round(.3*x,1),0.) if late else None
    k=dict(c=c,tr=tr); K=dict(c=np.where((c==1)&np.isfinite(tr),2,c),tr=tr)
    if late: k["tl"]=K["tl"]=tl
    if w: k["n"]=K["n"]=g.integers(1,4,n)
    k["x"]=x; K["x"]=np.column_stack([x,np.where(K["c"]==2,tr,x)])
    def mk(): return {float(a):2+.05*a*g.normal()+.3*g.normal() for a in(0.,.5,1.,1.4)}
    M={"m1":[mk() for _ in x],"m2":[mk() for _ in x]} if two else [mk() for _ in x]
    e=np.array([None if q==1 else "ab"[i%2] for i,q in enumerate(c)],object); Z=g.normal(size=(n,1))
    return k,K,M,e,Z
def cmp(name,F,k,K,**kw):
    r=[]
    for d in(k,K):
        try:
            m=F.fit(**d,**kw); r.append((m.neg_ll() if "two-stage" not in name else 0.,np.ravel(m.params)[-6:],m))
        except Exception as e: r.append(repr(e)[:330])
    if any(isinstance(q,str) for q in r): print("REFUSED",name,"same words" if (r[0]==r[1]) else "DIFFERENT",[q if isinstance(q,str) else "FITS" for q in r],flush=True); return None
    print("same   " if np.allclose(r[0][1],r[1][1],rtol=1e-7) and abs(r[0][0]-r[1][0])<1e-7 else "DIFFERS",name,r[0][0],r[1][0],np.round(r[0][1],4),np.round(r[1][1],4),flush=True); return r[0][2],r[1][2]
t0=time.time()
if which=="a":
    for nm in("WeibullJointPH","WeibullJointAFT"):
        F=getattr(sp,nm)
        for how in("joint",):
            for s,opt in((1,{}),(2,dict(late=True)),(3,dict(w=True))):
                k,K,M,e,Z=items(s,**opt)
                hw={} if how=="joint" else {"how":how}
                cmp(f"{nm} {how} {opt}",F,k,K,markers=M,**hw)
                if opt=={} : cmp(f"{nm} {how} Z",F,k,K,markers=M,Z=Z,**hw); cmp(f"{nm} {how} modes",F,k,K,markers=M,e=e,**hw)
                print(round(time.time()-t0),"s",flush=True)
if which=="b":
    F=sp.WeibullJointPH
    k,K,M,e,Z=items(5,two=True)
    cmp("two markers joint",F,k,K,markers=M); cmp("two markers two-stage",F,k,K,markers=M,how="two-stage"); cmp("two markers modes",F,k,K,markers=M,e=e)
