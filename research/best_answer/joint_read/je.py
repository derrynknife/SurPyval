"""Joint model a + b t with a Weibull hazard, by an integrator of my own: log L on the ways of Theorems 22 to 24 and on one more.
One item: (last age, 0 failed there / 1 running, readings [(t, y)...]). sigma = 1."""
import numpy as np
from scipy.special import logsumexp
GX,GW=np.polynomial.legendre.leggauss(12)
def panels(ed):
    ed=np.unique(ed); h=np.diff(ed)/2; m=(ed[1:]+ed[:-1])/2; return (m[:,None]+h[:,None]*GX).ravel(),(h[:,None]*GW).ravel()
def around(c,lo,hi,small,n=60):
    d=np.geomspace(small,max(hi-lo,small*10),n); e=np.r_[c-d,c,c+d]; return e[(e>lo)&(e<hi)]
def logG(b,t,T0,ze,be):   # log of beta*int_0^t (s/T0)^ze exp(ze b (s-T0)) ds
    top=t if b>=0 else min(t,-1/b); w=1/np.sqrt(ze)*1e-3
    s,q=panels(np.r_[0,around(top,0,t,min(1e-3/ze,1e-3)),t]); return np.log(be)+logsumexp(ze*(np.log(s/T0)+b*(s-T0))+np.log(q))
def item(t,run,rd,T0,ze,be,v,mb,sb):   # V~N(0,v^2), b~N(mb,sb^2), independent; log hazard = log be + ze(V+log(s/T0)+b(s-T0))
    c0=[mb]+[-1/T0]+([-np.log(T0/t)/(T0-t)] if t!=T0 and be>1 else [])
    lo,hi=mb-9*sb,mb+9*sb; sm=min(1/ze,v,sb)*1e-2; ed=np.r_[lo,hi,np.linspace(lo,hi,41)]
    for c in c0:
        if lo<c<hi: ed=np.r_[ed,around(c,lo,hi,sm,70)]
    bs,bw=panels(ed); y=np.array([q[1] for q in rd]);r=np.array([q[0] for q in rd]); out=np.empty(bs.size)
    for i,b in enumerate(bs):
        lg=logG(b,t,T0,ze,be); 
        # e^{ze V} G = e^u
        cut=-lg/ze; lo2,hi2=-9*v,9*v
        e2=np.r_[lo2,hi2,np.linspace(lo2,hi2,25)]; 
        if lo2-60/ze<cut<hi2+60/ze: e2=np.r_[e2,cut+np.linspace(-45,5,60)/ze,around(cut,lo2,hi2,1/ze,25)]
        V,q=panels(e2[(e2>=lo2)&(e2<=hi2)]); u=ze*V+lg
        lt=-np.exp(np.minimum(u,700.))+(0. if run else np.log(be)+ze*(V+np.log(t/T0)+b*(t-T0)))
        lp=-.5*(V/v)**2-np.log(v)-.5*np.log(2*np.pi)
        for a,z in zip(r,y): lp=lp-.5*(z-V-b*(a-T0))**2-.5*np.log(2*np.pi)
        out[i]=logsumexp(lt+lp+np.log(q))-.5*((b-mb)/sb)**2-np.log(sb)-.5*np.log(2*np.pi)
    return logsumexp(out+np.log(bw))
R=lambda s:[(.2,.1*s),(.5,.3),(.8,-.2*s)]
D={'5 failed, ages apart (k=1, n=0)':[(.5,0),(.6,0),(.75,0),(.9,0),(1.,0)],
 '4 failed, 1 outlived (2k=2 > n=1)':[(.5,0),(.7,0),(.9,0),(1.,0),(1.4,1)],
 '3 failed, 3 outlived (2k=2 <= n=3)':[(.5,0),(.8,0),(1.,0),(1.3,1),(1.4,1),(1.6,1)],
 '1 failed, 5 outlived (2k=2 <= n=5)':[(1.,0),(1.2,1),(1.3,1),(1.4,1),(1.5,1),(1.6,1)]}
if __name__=='__main__':
    import sys
    for j,(n,d) in enumerate(D.items()):
        if len(sys.argv)>1 and j!=int(sys.argv[1]): continue
        print(n)
        for nu in (1e-2,1e-3,1e-4,1e-5,1e-6):
            L=[item(t,run,R((-1)**i),1.,1/nu,1+1/nu,np.sqrt(nu),0.,1.) for i,(t,run) in enumerate(d)]
            print('   Theorem 22, nu %.0e: log L %.3f  '%(nu,sum(L)),np.round(L,2),flush=True)
        if sum(1-r for _,r in d)==1:
            for v in (1e-1,1e-2,1e-3,1e-4):
                ze=v**-1.5*30; L=[item(t,run,R((-1)**i),1.,ze,1+ze,v,-1.,np.sqrt(v)) for i,(t,run) in enumerate(d)]
                print('   the other way, sd of V %.0e: log L %.3f  '%(v,sum(L)),np.round(L,2),flush=True)
