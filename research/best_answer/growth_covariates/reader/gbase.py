import sys, json, warnings, signal
import numpy as np, surpyval as sp, surpyval.recurrent as rec
np.seterr(all="ignore")
SHAPES=("plain","rising","slowing","one event","one age","unlike","late","counts","far","scale small","scale big","two kinds")
def data(s):
    r=np.random.default_rng(7000+s); sh=SHAPES[s%len(SHAPES)]; m=int(r.integers(2,7)); T=30.; X=[];I=[];C=[];TL=[];N=[]
    z=(np.arange(m)%2).astype(float) if s//12%2 else np.round(r.normal(size=m),2)
    for i in range(m):
        k=int(r.integers(2,9)); a=0.; b=T
        if sh=="one event": k=1 if i==0 else 0
        if sh=="unlike": b=float(r.integers(10,60))
        if sh=="late": a=float(r.integers(1,15))
        pw={"rising":.5,"slowing":2.5}.get(sh,1.); pw=float(r.uniform(.4,2.5)) if sh in("unlike","late","two kinds","far","scale small","scale big") else pw
        t=np.sort(np.round(a+(b-a)*r.random(k)**pw,2)); t=np.clip(t,a+.01,b-.01)
        if sh=="one age": t=np.full(1,12.)
        X+=[*t,b];I+=[i]*(len(t)+1);C+=[0]*len(t)+[1];TL+=[a]*(len(t)+1)
    z=z+(300. if sh=="far" else 0.)
    x=np.array(X); f={"scale small":1e-6,"scale big":1e6}.get(sh,1.)
    return sh,x*f,np.array(I),np.array(C),np.array(TL)*f,z,m
def rec1(name,f,s,sh):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); signal.alarm(40)
        try:
            m=f(); q=m.neg_ll() if callable(getattr(m,"neg_ll",None)) else getattr(m,"_neg_ll",None); q=float(q) if np.ndim(q)==0 and not callable(q) else float(m.neg_ll) 
            o=dict(max=m.maximum,nll=q,p=[float(v) for v in np.ravel(m.params)])
        except SystemError: raise
        except Exception as e: o=dict(max="RAISES "+type(e).__name__,msg=str(e)[:230],nll=None,p=[])
        signal.alarm(0)
    o.update(name=name,seed=s,shape=sh,warn=[str(a.message)[:150] for a in w if issubclass(a.category,UserWarning)]); print(json.dumps(o),flush=True)
def slow(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,slow)
if __name__=="__main__":
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        sh,x,i,c,tl,z,m=data(s); Z=z[i][:,None]
        for q in ("GoelOkumoto","YamadaDelayedS","RayleighDefects","MusaOkumoto","InflectionS","CrowAMSAA","CoxLewis"):
            B=getattr(sp,q); kw=dict(i=i,c=c); 
            if tl.any(): kw["tl"]=tl
            if sh=="counts":
                w=30./int(4+s%5); L=np.arange(0,30-1e-9,w); xx=[];ii=[];nn=[]
                for u in range(m):
                    for a in L:
                        k=int(((x[(i==u)&(c==0)]>a)&(x[(i==u)&(c==0)]<=a+w)).sum()); xx.append([a,a+w]);ii.append(u);nn.append(k)
                xx=np.array(xx);ii=np.array(ii);nn=np.array(nn); keep=nn>=0
                X2=np.r_[xx[keep],np.c_[np.full(m,30.),np.full(m,30.)]]; I2=np.r_[ii[keep],np.arange(m)]; C2=np.r_[np.full(keep.sum(),2),np.ones(m,int)]; N2=np.r_[nn[keep],np.ones(m,int)]
                rec1(q,lambda:sp.ProportionalIntensityNHPP.fit(X2,z[I2][:,None],i=I2,c=C2,n=N2,baseline=B),s,sh)
            else:
                rec1(q,lambda:sp.ProportionalIntensityNHPP.fit(x,Z,baseline=B,**kw),s,sh)
                if s%3==0 and q!="InflectionS": rec1(q+" frailty",lambda:sp.ProportionalIntensityNHPP.fit(x,Z,baseline=B,frailty="gamma",**kw),s,sh)
