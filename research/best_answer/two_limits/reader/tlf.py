"""Fits with a parameter between two limits (lfp, zi, Beta4..) on dev and on the branch: label, value.  FIRST LAST"""
import sys,json,warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore"); np.seterr(all="ignore")
import signal
def _late(*a): raise TimeoutError("too long")
signal.signal(signal.SIGALRM,_late)
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2400]); fam=["Weibull","LogNormal","Gamma","LogLogistic","Exponential","Normal","ExpoWeibull"][s%7]; m=int(r.choice([8,20,60])); p=r.choice([1,1,.6])
    T=r.weibull(r.choice([.7,1.5,3]),m)*10+r.choice([0,5]); T[r.random(m)>p]=np.inf; end=r.uniform(6,25); x=np.minimum(T,end); c=(T>end).astype(int); D=dict(x=x,c=c)
    tl=0.
    if r.random()<.5: tl=x*r.random(m)*.9; D["tl"]=tl
    if r.random()<.35: tr=np.full(m,np.inf); k=(r.random(m)<.4)&(c==0); tr[k]=x[k]*(1+r.random(k.sum())); D["tr"]=tr
    K=dict(lfp=True) if r.random()<.75 else {}
    if fam not in("Normal",) and r.random()<.35: K["offset"]=True
    if not K or (r.random()<.2 and "tl" not in D and "tr" not in D):
        K["zi"]=True; D["x"]=np.where(r.random(m)<.2,0,x); D["c"]=np.where(D["x"]==0,0,c)
        K.pop("offset",None)
    signal.alarm(45)
    try:
        M=getattr(sp,fam).fit(**D,**K); o=[M.maximum,float(-M.neg_ll()),[float(v) for v in M.params],*[float(getattr(M,k,None) or 0) for k in ("gamma","lfp_p","zi_p")]]
    except Exception as e: o=[type(e).__name__+" "+str(e)[:60]]
    print(json.dumps([s,fam,sorted(K),sorted(D)]+o),flush=True)
