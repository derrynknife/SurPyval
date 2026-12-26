# is what the proof bounds the likelihood that the fit maximised? differences of the model's own log-likelihood against the family's, at random parameters
import warnings,numpy as np,collections,inspect,sys,time
import surpyval as sp
from surpyval.recurrent import CrowAMSAA,Duane,CoxLewis
from surpyval.recurrent import _frailty_proof as fp
from surpyval.recurrent.regression import ProportionalIntensityNHPP
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([4,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); worst=collections.defaultdict(float); err=collections.Counter()
while time.time()-t0<50:
    d=[CrowAMSAA,Duane,CoxLewis][rng.integers(3)]; fam=["gamma","lognormal","inverse_gaussian"][rng.integers(3)]; reg=rng.random()<.5; late=rng.random()<.4; clus=rng.random()<.4
    x=[];i=[];c=[];Z=[];tl=[]
    G=int(rng.integers(4,12))
    for g in range(G):
        T=float(rng.uniform(5,20)); s=float(rng.uniform(0,3)) if late else 0.; n=rng.poisson(3*rng.gamma(1,1)); e=np.sort(rng.uniform(s,T,n)).round(3); z=rng.normal(size=2)
        for a in list(e)+[T]: x.append(a);i.append(g);c.append(int(a==T));Z.append(z);tl.append(s)
    kw=dict(frailty=fam)
    if clus: kw["cluster"]={g:g//2 for g in range(G)}
    try:
        if reg: m=ProportionalIntensityNHPP.fit(np.array(x),np.array(Z),np.array(i),np.array(c),dist=d,tl=np.array(tl) if late else None,**kw)
        else: m=d.fit(np.array(x),np.array(i),np.array(c),tl=np.array(tl) if late else None,**kw)
    except Exception as ex: err[type(ex).__name__+str(ex)[:60]]+=1; continue
    lik=m._lik; key=(d.name if hasattr(d,"name") else str(d),fam,"Z" if reg else "","late" if late else "")
    f=fp.shared_histories(lik.dist,lik.layout,lik.Z)
    if f is None: C[key,"not of the form",m.maximum]+=1; continue
    h,line=f; F=fp._LAWS[fam](h); k=lik.k
    def both(p):
        phi=np.r_[line.to(p[:k]),p[k+1:]]; return float(F.value(h.at(phi[None]),np.array([[p[k]]]))[0]),-float(m._neg_ll(p))
    p0=np.nan_to_num(np.asarray(m.params,float)); D=[]
    for _ in range(5):
        p=p0.copy(); p[:k]*=np.exp(.2*rng.normal(size=k)) if d is not CoxLewis else 1; p[:k]+=(.05*rng.normal(size=k) if d is CoxLewis else 0); p[k]=np.exp(rng.normal()); p[k+1:]+=.3*rng.normal(size=len(p)-k-1); D.append(both(p))
    D=np.array(D); off=np.ptp(D[:,0]-D[:,1])/(1+np.abs(D).max()); C[key[1:],m.maximum]+=1; worst[key[:2]]=max(worst[key[:2]],off)
print(sum(C.values())); [print(k,v) for k,v in sorted(C.items(),key=str)]; print(dict(worst)); print(err)
