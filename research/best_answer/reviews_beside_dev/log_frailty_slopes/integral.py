"""log_frailty_slopes beside sums over 40,000 nodes in long double (x86-64)"""
import warnings,numpy as np; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from mpmath import mp,digamma,log as mlog; from surpyval.recurrent import joint_frailty as J
X=np.longdouble; mp.dps=40; r=np.random.default_rng(9500); W={}
def ref(D,A,lB,al,th,fam):
    D,A,lB,al,th=map(X,(D,A,lB,al,th)); k=1/th
    if fam=="gamma": lg=lambda w:k*(w-np.expm1(w))
    else: lg=lambda w:-w*w/(2*th)
    h=lambda w:D*w-A*np.exp(w)-np.exp(np.minimum(lB+al*w,X(5000)))+lg(w)
    lo,hi=X(-60)*max(1,np.sqrt(th)),X(40)*max(1,np.sqrt(th))
    if fam=="gamma" : lo=min(lo,-X(100)*th)
    for _ in range(14):
        w=np.linspace(lo,hi,4001); v=h(w); v=np.where(np.isnan(v),-np.inf,v); m=v.max(); ok=np.flatnonzero(v>m-90); a,b=max(ok[0]-1,0),min(ok[-1]+1,4000)
        if (b-a)>3000: break
        lo,hi=w[a],w[b]
    w=np.linspace(lo,hi,40001); v=h(w); p=np.exp(v-v.max()); p/=p.sum(); u=np.exp(w); T=np.exp(np.minimum(lB+al*w,X(5000)))
    if fam=="gamma": kk=mp.mpf(1)/mp.mpf(float(th)); c=X(mp.nstr(digamma(kk)-mlog(kk),30)); bt=k*k*(np.sum(p*(np.expm1(w)-w))+c)
    else: bt=np.sum(p*w*w)/(2*th*th)-1/(2*th)
    return [float(q) for q in(np.sum(p*w),-np.sum(p*u),-np.sum(p*T),-np.sum(p*w*T),bt)]
n=0
import sys
for j in range(int(sys.argv[1])):
    fam=("gamma","lognormal")[j%2]; th=float(np.exp(r.uniform(np.log(1e-6),np.log(50)))); al=float(r.choice([0,1,-1,r.normal()*3,40*r.normal(),300.]))
    D=float(r.integers(0,12)); A=float(np.exp(r.normal(0,1.5))); lB=float(r.choice([-np.inf,r.normal(0,2),-20.]))
    f=np.array([v[0] for v in J.log_frailty_slopes(np.array([D]),np.array([A]),al,th,fam,np.array([lB]))]); t=np.array(ref(D,A,lB,al,th,fam)); n+=1
    if np.isnan(f).any(): W["nan",fam]=W.get(("nan",fam),0)+1; continue
    e=abs(f-t)/np.maximum(abs(t),1e-3); g=int(np.floor(np.log10(th)))
    w=W.setdefault((fam,g),[0]*5); 
    for q in range(5): w[q]=max(w[q],e[q])
    if e.max()>1e-5 : print(fam,"theta %.3g alpha %.3g D %g A %.3g logB %.3g"%(th,al,D,A,lB),f,t)
for k in sorted(W,key=str): print(k,W[k] if k[0]=="nan" else ["%.0e"%v for v in W[k]])
