"""The sums of direct_gamma: against 60 digits, and against 24 places on a net four times as fine."""
import numpy as np,mpmath as mp,surpyval.univariate.parametric.fitters.direct_gamma as d; mp.mp.dps=60; np.seterr(all="ignore"); rng=np.random.default_rng([281228,3])
G24=np.polynomial.legendre.leggauss(24); keep=(d._PLACES,d._WEIGHTS,d._PIECE,d._FALL)
def fine(k,w,m):
    d._PLACES,d._WEIGHTS=.5*(G24[0]+1),.5*G24[1]; d._PIECE,d._FALL=.1,.375
    r=d._cut_off(k,w,m); d._PLACES,d._WEIGHTS,d._PIECE,d._FALL=keep; return r
worst=[(0,)]*6; f=d._Cut._fields
for i in range(6000):
    k=10**rng.uniform(-3,6.5); m=10**rng.uniform(-3,2.77) ; a=np.sort(np.r_[rng.uniform(-1,1,12)*np.sqrt(2*m/k)]); a=np.where(a>0,np.log1p(a),a) if k>1 else a*(1 if i%2 else 1/np.sqrt(k)); a=np.maximum(a,-600/min(k,1)); most=k*float(d._fall(a[-1:])[0]) if a[-1]>0 else 0.
    if not most<600: continue
    A,B=d._cut_off(k,a,most),fine(k,a,most); scale=[np.maximum(1,abs(B[0])),np.maximum(1,1+k*d._fall(a)*(a>0)),np.maximum(1,1+np.sqrt(np.maximum(0,k*d._fall(a)*(a>0)))+k*d._fall(a)*(a>0))/np.sqrt(k)]
    scale+=[scale[1]**2,scale[2]*scale[1],scale[2]**2*k]
    for j in range(6):
        e=abs(A[j]-B[j])/scale[j]; h=int(np.nanargmax(e)) if np.isfinite(e).any() else 0
        if not np.isfinite(e).all(): print("not finite",k,a[~np.isfinite(e)][:3],f[j])
        if e[h]>worst[j][0]: worst[j]=(float(e[h]),k,float(a[h]))
for j in range(6): print("6 places beside 24 on a finer net",f[j],worst[j])
def exact(k,w):
    k,w=mp.mpf(k),mp.mpf(w); P=lambda v:k*(mp.expm1(v)-v); b=k*(mp.log(k)-mp.psi(0,k)); A=k*k*mp.psi(1,k)-k; e=mp.expm1
    s=1/mp.sqrt(k) if k>1 else mp.mpf(1); pts=[w]; x=max(w,-200/k)
    for g in mp.linspace(0,40,60): pts.append(x+g*s if k>1 else x+g*g/1600*(6+mp.log(1+1/k)-x))
    pts=sorted(set(pts)); I=lambda q:mp.quad(lambda v:q(v)*mp.exp(-P(v)),pts); T=I(lambda v:1); N=mp.gamma(k)*mp.exp(k)*k**-k; s1=I(lambda v:b-P(v))/T; x1=I(e)/T
    return [mp.log(T/N),s1,x1,s1+I(lambda v:(b-P(v))**2)/T-A-s1**2,x1+I(lambda v:(b-P(v))*e(v))/T-s1*x1,k*I(lambda v:e(v)**2)/T-1-x1-k*x1**2]
W=[(0,)]*6
for i in range(150):
    k=10**rng.uniform(-2.5,5); m=10**rng.uniform(-2,2); z=np.sqrt(2*m); a=np.array([np.log1p(z/np.sqrt(k)) if i%2 else -z/np.sqrt(k)*(1 if k>1 else 1/np.sqrt(k))]); most=k*float(d._fall(a)[0]) if a[0]>0 else 0
    if not most<600: continue
    A=d._cut_off(k,a,most); B=exact(k,a[0])
    for j in range(6):
        e=float(abs(mp.mpf(float(A[j][0]))-B[j])/abs(B[j])) if abs(B[j])>1e-14 else 0
        if e>W[j][0]: W[j]=(e,k,float(a[0]),float(B[j]))
for j in range(6): print("relative to 60 digits",f[j],W[j])
