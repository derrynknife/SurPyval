"""The three lower bounds of Lemma 3 (README) against the likelihood itself, 40
digits: L(k, t) >= f(k) + T(k) t - Q t^2 at any k, near the top or not.
python lemma3.py LAST"""
import sys,numpy as np,mpmath as mp
mp.mp.dps=40; M=mp.mpf; low={}
def lS(u): return mp.log(mp.erfc(u/mp.sqrt(2))/2)
for seed in range(int(sys.argv[1])):
    r=np.random.default_rng([seed,79]); s=M(float(r.random())); l=s*M(float(r.random())); w=s-l; E=M(float(10**r.uniform(-3,0))); e=s+E; k=int(r.integers(0,3)); eta=M(float(10**r.uniform(-2,3))); t=M(float(10**r.uniform(-6,0)))
    # flat LogNormal, t = b^2, where t*up <= 1/4
    up=s/eta+1/eta**2; tt=t/(4*up); b=mp.sqrt(tt)
    if k<2:
        got=lS((eta+tt*s)/b)-lS((eta+tt*l)/b)+w*eta; T=-((s*s-l*l)/2+w/eta); Q=0
        if k==0: u=(eta+tt*s)/b; got+=mp.log(b)-u*u/2-mp.log(2*mp.pi)/2-lS(u)-mp.log(eta); T+=up; Q=M(5)/2*up**2
        low.setdefault("LogNormal",[]).append((got-T*tt+Q*tt**2)/tt)
    if k==1:
        m=(e+s)/2; u=m/eta+1/eta**2; tt=t/(4*u); b=mp.sqrt(tt); c=0
        H=mp.log(mp.erfc((eta+tt*s)/b/mp.sqrt(2)))-mp.log(mp.erfc((eta+tt*e)/b/mp.sqrt(2))); x=eta*E
        low.setdefault("LogNormal range",[]).append((mp.log(-mp.expm1(-H))-mp.log(-mp.expm1(-x))-E*(m+1/eta)/mp.expm1(x)*tt+M(5)/2*u*u*tt*tt)/tt)
    # flat Weibull, t = b <= 1
    x=eta*E; H0=eta*w; Hw=eta*(mp.exp(t*s)-mp.exp(t*l))/t
    got=-(Hw-H0); T=-eta*(s*s-l*l)/2; Q=eta*w*mp.e/2
    if k==0: got+=t*s; T+=s
    if k==1: Hr=eta*(mp.exp(t*e)-mp.exp(t*s))/t; got+=mp.log(-mp.expm1(-Hr))-mp.log(-mp.expm1(-x)); T+=eta*(e*e-s*s)/2/mp.expm1(x); Q+=((e+s)/2)**2/2
    low.setdefault("Weibull",[]).append((got-T*t+Q*t*t)/t)
    # a window [l, l+E], density e^{-eta v - t v^2/2}
    th=eta*(1 if r.random()<.5 else -1); g=lambda v,c:mp.exp(-th*(v-(l if th>0 else e))-c*v*v/2); cut=[l,e] if abs(th*E)<20 else ([l,l+20/abs(th),e] if th>0 else [l,e-20/abs(th),e])
    lo,hi=l,e; cut=mp.linspace(cut[0],cut[1],3)+mp.linspace(cut[1],cut[2],4)[1:] if len(cut)==3 else cut
    Z0=mp.quad(lambda v:g(v,0),cut); Zt=mp.quad(lambda v:g(v,t),cut); m2=mp.quad(lambda v:v*v*g(v,0),cut)/Z0; m4=mp.quad(lambda v:v**4*g(v,0),cut)/Z0
    low.setdefault("window",[]).append((mp.log(Z0/Zt)-t*s*s/2-(m2-s*s)/2*t+m4/8*t*t)/t)
for a,v in low.items(): print(a,len(v),"least of (likelihood - bound)/t",mp.nstr(min(v),4),"below -1e-20:",sum(x<-M(10)**-20 for x in v))
