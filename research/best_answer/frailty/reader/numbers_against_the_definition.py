"""Each number the proof uses, against the definition: the group's integral by quadrature in 30 digits, the pieces C + P, the bounds of Theorem 10, the constant; counts n above 1, two causes."""
import sys,time,warnings,numpy as np,mpmath as mp,surpyval as sp
from collections import Counter
from surpyval.univariate.regression.frailty import _variance_proof as V,_other_variance_proof as O
mp.mp.dps=30; warnings.simplefilter("ignore"); np.seterr(all="ignore")
def lap(fam,D,H,th):
    n=mp.mpf(1)/th; H=mp.mpf(H)
    if fam=="gamma": f=lambda w:mp.exp(D*w-H*mp.exp(w)+n*(w-mp.exp(w)))*n**n/mp.gamma(n)
    elif fam=="lognormal": f=lambda w:mp.exp(D*w-H*mp.exp(w)-n*w*w/2)*mp.sqrt(n/2/mp.pi)
    else: f=lambda w:mp.exp(D*w-H*mp.exp(w)-w/2-n*(mp.cosh(w)-1))*mp.sqrt(n/2/mp.pi)
    s=mp.sqrt(th)*12+6; return mp.log(mp.quad(f,mp.linspace(-s*2 if fam=="gamma" else -s,s,25)))
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); worst=Counter(); k=0
def note(a,v): worst[a]=max(worst[a],float(v))
while time.time()-t0<45:
    k+=1; N=int(rng.integers(5,12)); G=int(rng.integers(2,5)); inv=rng.integers(0,G,N); inv=np.unique(inv,return_inverse=True)[1]; G=inv.max()+1
    x=np.round(rng.weibull(1.5,N)*5+.2,1); C=1+k%2; cause=rng.integers(-1,C,N); n=rng.integers(1,4,N).astype(float); Z=np.round(rng.normal(size=(N,1)),1)
    if not all((cause==j).any() for j in range(C)): continue
    nm=["Weibull","Exponential"][k%3==0]; cs=[V.Cause(nm,np.array([rng.uniform(3,9),rng.uniform(.7,2)]) if nm=="Weibull" else np.array([rng.uniform(.05,.3)]),rng.normal(size=1)*.5,np.array([0])) for _ in range(C)]
    L=V.Layout(x,cause,n,Z,inv,cs); A=L.atoms; ph=L.to_phi(); th=float(rng.choice([.05,.4,2.]))
    # the definition
    def haz(j):
        c=cs[j]; r=np.exp(Z[:,0]*c.beta[0])
        return ((x/c.params[0])**c.params[1]*r,c.params[1]/c.params[0]*(x/c.params[0])**(c.params[1]-1)*r) if nm=="Weibull" else (c.params[0]*x*r,c.params[0]*r)
    H=sum(np.bincount(inv,n*haz(j)[0],G) for j in range(C)); D=np.bincount(inv,n*(cause>=0),G).astype(int); ev=sum(float((n*(cause==j))@np.log(haz(j)[1])) for j in range(C))
    for fam in ("gamma","lognormal","inverse_gaussian")[: 1 if C==2 else 3]:
        true=ev+float(sum(lap(fam,int(d),h,th) for d,h in zip(D,H)))
        if fam=="gamma":
            here=ph[None].copy(); here[:,A.levels]+=np.log(th); v=A._terms(here,A.D[None]+1/th,1.,False)[0][0]+V._rising(A.D,np.array([1/th]))[0]
        else:
            here=ph.copy(); here[A.levels]+=np.log(1/th)*(fam!="lognormal"); v=O._Profile(A,fam,ph).terms(here,1/th)[0]
        note(fam+" value",abs(v+L.constant-true)/(1+abs(true)))
        # the slope in theta against its bound at the same point
        h=1e-4; sl=float(sum(lap(fam,int(d),q,th+h)-lap(fam,int(d),q,th-h) for d,q in zip(D,H)))/(2*h)
        F=V._Slope(A,ph,np.eye(A.d)*1e-9,th).at if fam=="gamma" else O._slope(A,fam,ph,np.eye(A.d)*1e-9,th,1e-3).at
        note(fam+" slope above its bound",max(sl-F,0)); 
        q=float(D@H) if fam!="lognormal" else float(H.sum()*np.expm1(th/2)/th)
        drop=ev-H.sum()-true; note(fam+" falls faster than q",max(drop-th*q,0))
        if fam=="lognormal":
            p0=ev-L.constant-float(D[D>0]@np.log(H[D>0])); cap=.5*(D>0).sum()*np.log(1/th/2/np.pi)+sum(float(mp.loggamma(int(d))) for d in D if d)+p0
            note("lognormal end below the value",max(true-L.constant-cap,0))
print(k,dict(worst))
