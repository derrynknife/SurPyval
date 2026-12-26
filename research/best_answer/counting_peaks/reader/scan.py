"""The peaks of the ridge by a scan of its own, against the proven count. Seeds 61000 + s."""
import sys; sys.path.insert(0,sys.argv[1])
import numpy as np, count_peaks as cp
np.seterr(all="ignore")
def L(b,p,q):  # log of int_p^q e^{bt} dt, p may be -inf
    d=q-p; u=b*d; z=np.where(np.isfinite(p),np.where(np.abs(u)<1e-8,np.log(np.where(np.isfinite(d),d,1))+b*q-u/2,np.where(u>0,b*q+np.log(-np.expm1(-np.abs(u)))-np.log(np.abs(b)),b*p+np.log(-np.expm1(-np.abs(u)))-np.log(np.abs(b)))),b*q-np.log(np.abs(b))); return z
def ridge(b,fam,x,f,l,r):
    X,l_,r_=(x,l,r) if fam=="Gompertz" else (np.log(x),np.log(l),np.log(r)); a=L(b,l_,X); U=f&np.isfinite(r); A=L(b,l_[U],r_[U]); S=np.logaddexp.reduce(a); nf=f.sum(); no=(f&~U).sum(); D=np.exp(A-S)
    slope=lambda c: no/c+sum((1-w/np.expm1(w) if w>1e-6 else w/2)/c for w in c*D)-1
    if no==0 and D.sum()/2<=1: return -np.inf,None
    lo,hi=1e-12,1.
    while slope(hi)>0: hi*=2
    for _ in range(200):
        c=np.sqrt(lo*hi); lo,hi=(c,hi) if slope(c)>0 else (lo,c)
        if hi/lo-1<1e-14: break
    w=c*D; return nf*(np.log(c)-S)+b*X[f].sum()-c-np.log(-np.expm1(-w)).sum(),c
def scan(fam,x,f,l,r):
    s=max(x)-min(l) if fam=="Gompertz" else 1.; B=np.sort(np.r_[-np.geomspace(1e-3,60,1500)/s,np.geomspace(1e-3,60,1500)/s]) if fam=="Gompertz" else np.geomspace(1e-3,60,3000)
    v=np.array([ridge(b,fam,x,f,l,r)[0] for b in B]); k=[i for i in range(1,len(v)-1) if v[i]>v[i-1]+1e-9*0 and v[i]>=v[i+1] and np.isfinite(v[i-1]) and np.isfinite(v[i+1])]
    return [float(B[i]) for i in k if v[i]-min(v[max(i-25,0)],v[min(i+25,len(v)-1)])>1e-9]
def one(tag,fam,x,f,l,r):
    x,f,l,r=[np.asarray(a,d) for a,d in ((x,float),(f,bool),(l,float),(r,float))]
    a=scan(fam,x,f,l,r)
    try: z=[(p+q)/2 for p,q,k in cp.Sample(fam,x,f,l,r).count() if k=="peak"]
    except cp.NotSettled as e: z=str(e)[:60]
    bad=not isinstance(z,str) and len(z)!=len(a); print("DIFFER" if bad else "same" if not isinstance(z,str) else "unsettled",tag,fam,[round(q,5) for q in a],z if isinstance(z,str) else [round(q,5) for q in z],flush=True)
if sys.argv[2]=="ex":
    X=[1,2,2,6,19,21,28]; R=[40,60,200,200,90,200,45,200]
    for F in ("Gompertz","Weibull"):
        for last in (50,60,70): one(last,F,X+[last],[1]*8,[0]*8,[200]*8)
        one("own r",F,X+[50],[1]*8,[0]*8,R); one("late",F,X+[50,30,60],[1]*8+[0]*2,[0,0,1,0,5,10,0,20,0,25],R+[np.inf]*2)
    one("own end",'Weibull',[5,9,3],[1,1,0],[0,0,0],[5,np.inf,np.inf])
    one("own end",'Gompertz',[5,9,3],[1,1,0],[0,0,0],[5,np.inf,np.inf])
else:
    for s in range(int(sys.argv[2]),int(sys.argv[3])):
        r=np.random.default_rng(61000+s); m=int(r.integers(3,11)); x=np.round(np.exp(r.uniform(0,4,m)),1); l=np.where(r.random(m)<[0,.5,1.][s%3],np.round(x*r.random(m)*.9,1),0.); R=np.round(x*(1+r.exponential(1.5,m))+.1,1); f=r.random(m)<.8; f[0]=True; R=np.where(~f|(r.random(m)<[.4,0,0,.9][s%4]),np.inf,R)
        for F in ("Gompertz","Weibull"): one(s,F,x,f,l,R)
