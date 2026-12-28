# the series against 60 digits; arrays with near and far; the value by the two roads at the seam; subclasses. seeds first
import numpy as np,mpmath as mp,warnings,surpyval as sp; warnings.simplefilter("ignore"); mp.mp.dps=60
from surpyval.utils import normal as N; from surpyval.univariate.parametric import _far_windows as F
print(N.__file__)
def g(z):
    a=-mp.mpf(float(z))
    r=mp.sqrt(2/mp.pi)*mp.e**(-a*a/2)/mp.erfc(a/mp.sqrt(2)) if a<1e3 else a+1/a-2/a**3+10/a**5-74/a**7+706/a**9-8162/a**11
    return float(r-a)
R=np.random.default_rng(7); h=np.nextafter
Z=np.r_[h(-100,0),-100,h(-100,-1e9),-100.5,-1e160,-1e300,-10**R.uniform(2,9,4000)]
for name,z in(("alone",[Z[i:i+1] for i in range(len(Z))]),("all below",[Z[2:]]),("near and far in one",[np.r_[Z,-3.,2.]])):
    v=np.concatenate([np.atleast_1d(N._gap_far_out(q)) for q in z]); w=np.array([g(t) if t<0 and t>-1e150 else N.gap_raw(t) for t in np.concatenate(z)]); print(name,"greatest relative error %.1e"%np.max(np.abs(v-w)/w))
print("-inf",N._gap_far_out(np.array([-np.inf,-200.])),N.gap_raw(np.array([-np.inf,-200.])),"nan",N._gap_far_out(np.array([np.nan,-200.])))
W=0;c=0
for i in range(4000):
    z=-10**R.uniform(2,8); by=10**R.uniform(-12,-3)*(1 if R.random()<.5 else -1); by=(z)-(z-by)
    a,b=mp.mpf(z),mp.mpf(z)-mp.mpf(by)
    L=lambda t:(mp.log(mp.erfc(-t/mp.sqrt(2))) if t>-1e4 else -t*t/2-mp.log(-t)+mp.log(sum(q/t**k for q,k in((1,0),(-1,2),(3,4),(-15,6),(105,8),(-945,10)))))
    if (a>-1e4)!=(b>-1e4) or by==0: continue
    e=L(a)-L(b); v=float(N.log_ndtr_apart(np.array([z]),np.array([by]))[0]); s=max(abs(v-e),abs(-v-e)) if 0 else min(abs(v-e),abs(v+e)); W=max(W,float(s/abs(e))); c+=1
print("log_ndtr_apart, close places:",c,"greatest relative error %.1e"%W)
from autograd import value_and_grad,grad
import autograd.numpy as anp
A=0;n=0;used=[0];f=F.ll_far_out
def spy(*a):
    v=f(*a); used[0]+=v is not None; return v
F.ll_far_out=spy
D0=0
for s in range(3500):
    r=np.random.default_rng([126,s]); nm=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic")[s%7]; D=getattr(sp,nm); k=(1e-6,1.,1e6)[s%3]; m=int(r.integers(2,7)); a=r.uniform(1,3,m); b=a+10**r.uniform(-3,.3,m); u=np.sort(r.uniform(.05,.95,(2,m)),axis=0); c=r.choice([0,1,-1],m)
    d=sp.SurpyvalData((a+(b-a)*u[0])*k,c=c,n=np.ones(m,int),t=np.c_[a,b]*k); side=r.random()<.5; q=r.uniform(.2,.7) if side else r.uniform(4,6); far=r.uniform(60,250)
    if nm in("Weibull","LogLogistic"): p=[q*k,(np.log(1e4)/np.log(2/q)*r.uniform(.9,1.1) if nm=="Weibull" and side else far*r.choice([1,60]))]
    elif nm=="LogNormal": p=[np.log(q*k),1/far]
    else: p=[q*k,k/(r.uniform(4,7) if (nm=="Gumbel" and side) or (nm=="GumbelLEV" and not side) else far*(1 if nm=="Normal" else 60))]
    p=np.array(p); fn=lambda P:D._neg_ll_func(d,P[0],P[1],0.,0.,1.); used[0]=0; v=float(fn(p)); 
    if not used[0] or not np.isfinite(v): continue
    n+=1; w,gr=value_and_grad(fn)(p); A=max(A,abs(v-w)/max(1,abs(v)))
    e=1e-6*np.abs(p); fd=np.array([(float(fn(p+e*np.eye(2)[j]))-float(fn(p-e*np.eye(2)[j])))/(2*e[j]) for j in(0,1)]); D0=max(D0,np.max(np.abs(fd-gr)*np.abs(p))/max(1,abs(v)))
print("seam:",n,"values by both roads, greatest relative difference %.1e; slope against differences of the new values %.1e"%(A,D0))
class Mine(type(sp.Weibull)): pass
print("family_of a subclass:",F.family_of(Mine.__new__(Mine)),"| of Weibull:",F.family_of(sp.Weibull))
