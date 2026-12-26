"""law_above beside 40-digit likelihoods: does it say yes where the exact law is not above?"""
import numpy as np,time
from mpmath import mp,mpf as M
mp.dps=40
import surpyval.utils.law_above_the_limit as L
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all='ignore'); w=0;wk='';n0=0;T=time.time()
def F(a,b,eta,q): # log int_a^b exp(-eta y-q y^2/2)
    r=mp.sqrt(q); z=lambda y:(eta+q*y)/r
    lo=lambda y:mp.erfc(z(y)/mp.sqrt(2)); hi=lambda y:mp.erfc(-z(y)/mp.sqrt(2))
    c=eta**2/(2*q)+mp.log(mp.sqrt(mp.pi/(2*q)))
    A=(lo(a) if a>-mp.inf else M(2)); B=(lo(b) if b<mp.inf else M(0)); d=A-B
    if a>-mp.inf and b<mp.inf and z(a)<0: d=hi(b)-hi(a)
    if a==-mp.inf: d=hi(b)
    return c+mp.log(d)
for s in range(4000):
    if time.time()-T>90: break
    r=np.random.default_rng([23,s]); l=r.random()*.8 if r.random()<.75 else -np.inf; a=max(l,0.); y=a+(1-a)*r.random(); R=y+10.**r.uniform(-6,0) if r.random()<.7 or l==-np.inf else np.inf; e=float(10.**r.uniform(-3,4)*r.choice([-1,1]))
    if R==np.inf: e=abs(e)
    if l==-np.inf: e=-abs(e)
    j=int(r.integers(0,24)); q=4.**-j; one=np.ones(1)
    v,z=L._in_windows(Seen(one*y,one*y,one*l,one*R,np.ones((1,1)),one,1e-10,0.),one*e,q)
    mp.dps=60+int(min(e*e/2/q,4e7)**.5*0+0) if 0 else 60
    if e*e/2/q>4e3: continue
    mp.dps=60+int(e*e/2/q/2.3); X=-M(float(e))*M(y)-M(q)*M(y)**2/2-F(M(l) if l>-np.inf else -mp.inf,M(R) if R<np.inf else mp.inf,M(e),M(q)); d=abs(float(X-M(float(v[0]))))/float(z[0]); n0+=1
    if d>w: w=d; wk=(s,l,y,R,e,q,float(v[0]),float(X))
print(n0,'units; worst error as a share of its terms',w,'(1e-12 allowed)',wk)
