"""Units with a range under a LogNormal, beside mpmath"""
import numpy as np
from mpmath import mp,mpf as M
import surpyval.utils.law_above_the_limit as L
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all='ignore'); w=0;wk=0;c=0
for s in range(700):
    r=np.random.default_rng([24,s]); l=r.random()*.7; a=l+(1-l)*r.random()*.9; e=a+10.**r.uniform(-9,0); eta=float(10.**r.uniform(-3,2.3)*r.choice([1,1,-1])); q=4.**-int(r.integers(0,14))
    if eta*eta/2/q>3e3: continue
    mp.dps=50+int(eta*eta/2/q/2); o=np.ones(1); v,z=L._gathered(Seen(o*a,o*e,o*l,o*np.inf,np.ones((1,1)),o,1e-10,0.),o*eta,q)
    lS=lambda y:mp.log(mp.erfc((M(eta)/mp.sqrt(M(q))+mp.sqrt(M(q))*M(y))/mp.sqrt(2))/2); A,B,C=lS(l),lS(a),lS(e); X=B-A+mp.log(-mp.expm1(C-B)); d=abs(float(X-M(float(v[0]))))/float(z[0]); c+=1
    if d>w: w=d;wk=(s,l,a,e,eta,q,float(v[0]),float(X))
print(c,'units with a range; worst error as a share of the terms %.2g (1e-12 allowed)'%w,wk)
