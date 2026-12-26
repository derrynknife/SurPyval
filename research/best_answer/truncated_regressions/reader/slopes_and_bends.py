"""Lemmas 14 to 18 in the code, one kind of row at a time: the bounds of the
slopes, of the second derivative, and of what is left of a slope far out."""
import sys, numpy as np, mpmath as mp
import surpyval.utils.covering_laws as cl
from collections import Counter
np.seterr(all="ignore"); mp.mp.dps=60; law=sys.argv[1]; inf=np.inf; C=Counter(); bad=Counter()
src=open(__file__.replace("slopes_and_bends","each_ceiling")).read()
exec(src[src.index("def row("):src.index("count=Counter()")])
hold=len(sys.argv)>4
if hold: kinds=[k for k in kinds if k[0]>-inf]
F=lambda k,mu,b: row(*k,mu,b) if not hold else rowe(*k,mu)
def rowe(l,s,e,r,mu):
    h=mp.exp(mp.mpf(mu)); f=lambda A,B:mp.mpf(1) if B==inf else -mp.expm1(-h*(mp.mpf(B)-A))
    return -h*(mp.mpf(s)-l)+(mp.log(h) if s==e else mp.log(f(s,e)))-mp.log(f(l,r))
# 'row' turns its arguments to floats: keep them exact for differences
src2=src[src.index("def row("):src.index("# all kinds")].replace("mp.mpf(float(mu)),mp.mpf(float(b))","mp.mpf(mu),mp.mpf(b)"); exec(src2)
def der(k,m,b):
    h=mp.mpf(10)**-16; f=lambda i,j: F(k,mp.mpf(m)+i*h,mp.mpf(b)+j*h)
    f0=f(0,0); g=[(f(1,0)-f(-1,0))/2/h]; H=[(f(1,0)+f(-1,0)-2*f0)/h/h]
    if not hold:
        g.append((f(0,1)-f(0,-1))/2/h); H+= [(f(1,1)-f(1,-1)-f(-1,1)+f(-1,-1))/4/h/h,(f(0,1)+f(0,-1)-2*f0)/h/h]
    return [float(x) for x in g],[float(x) for x in H]
for seed in range(int(sys.argv[2]),int(sys.argv[3])):
  for q,k in enumerate(kinds):
    rng=np.random.default_rng([seed,q,63]); L=cl.LAWS[law](np.ones((1,1)),*(np.array([v]) for v in (*k,1.)))
    b0=0. if hold else float(np.exp(rng.normal()*1.2)*(rng.random()<.8)); b1=b0+(0 if hold else float(10**rng.uniform(-2,1)))
    lo=rng.normal()*4; hi=lo+10**rng.uniform(-2,1); one=lambda v:np.array([v])
    R=L.slope_ranges(one(one(lo)),one(one(hi)),one(b0),one(b1))
    T={}
    for side in (1.,-1.):
        far=rng.uniform(0,6); T[side]=(far,L.tails(one(one(side)),one(one(-far)),one(b0),one(b1)))
    for _ in range(3):
        b=b0+(b1-b0)*rng.choice([0,1,rng.random()]); b=max(b,1e-6) if not hold else 0.
        m=lo+(hi-lo)*rng.choice([0,1,rng.random()])
        g,_=der(k,m,b)
        for j in range(len(g)):
            a,z=R[2*j][0,0],R[2*j+1][0,0]; C["slope" if np.isfinite(a) and np.isfinite(z) else "slope open"]+=1
            t=1e-9*(1+abs(g[j]))
            if a>g[j]+t or z<g[j]-t: bad["slope"]+=1; print("SLOPE",k,j,(a,g[j],z),m,b,(lo,hi,b0,b1)) if bad["slope"]<4 else 0
        for side,(far,(a,z)) in T.items():
            a,z=a[0,0],z[0,0]
            if not np.isfinite(a) and not np.isfinite(z): C["tail none"]+=1; continue
            m=side*(far+rng.exponential()*2*(rng.random()<.8)); s=der(k,m,b)[0][0]*side*np.exp(abs(m)); C["tail"]+=1
            t=1e-8*(1+abs(s))
            if a>s+t or z<s-t: bad["tail"]+=1; print("TAIL",k,side,(a,s,z),m,b) if bad["tail"]<4 else 0
    # the second derivative over an ellipse
    if hold: at=np.array([rng.normal()*2,0.]); S=np.array([[rng.uniform(.1,1)],[0.]])
    else: at=np.array([rng.normal()*2,np.exp(rng.normal())]); S=np.tril(rng.normal(size=(2,2)))*np.array([[.5],[.3*at[1]]])
    Rr=10**rng.uniform(-2,0); N=L.above(at,S,Rr)
    if N is None: C["bend none"]+=1; continue
    for _ in range(3):
        w=rng.normal(size=S.shape[1]); w*=rng.choice([1,rng.random()])/np.linalg.norm(w)*Rr; p=at+S@w
        if not hold and p[1]<=1e-6: continue
        H=der(k,*p)[1]; D=N-(np.array([[H[0],0],[0,0]]) if hold else np.array([[H[0],H[1]],[H[1],H[2]]])); C["bend"]+=1
        if hold: D=D[:1,:1]
        if np.linalg.eigvalsh(D).min()<-1e-7*(1+np.abs(N).max()): bad["bend"]+=1; print("BEND",k,D,at,p) if bad["bend"]<4 else 0
print(law,"b held" if hold else "",len(kinds),dict(C),"outside:",dict(bad))
