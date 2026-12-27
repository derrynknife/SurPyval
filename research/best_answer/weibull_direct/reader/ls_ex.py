"""The example below 0.95 for Theorem 9, and Theorem 21's groups, in plain numbers. No random numbers."""
import numpy as np, mpmath as mp
from scipy.optimize import brentq
mp.mp.dps=40;t=np.log(np.r_[39.,np.full(11,90.)]/100);r,m=12,100;N=r+m;lx=np.log(np.r_[39.,np.full(11,90.)]).sum()
def full(b,a,p):
    x=[mp.mpf(39)]+[mp.mpf(90)]*11;S=lambda v:mp.exp(-(v/a)**b)
    return mp.fsum(mp.log(p*b/a*(v/a)**(b-1)*S(v)) for v in x)+100*mp.log(1-p+p*S(mp.mpf(100)))
def prof(b):
    s=np.exp(b*t).sum();c=r/(s+m);c0=-np.log(1-r/N)
    if c>c0:
        g=lambda c:r/c-s-r/np.expm1(c);hi=1.
        while g(hi)>0:hi*=2
        c=brentq(g,c0*(1-1e-9),hi,xtol=1e-14)
    p=min(1,r/N/-np.expm1(-c));return float(full(mp.mpf(b),100*mp.mpf(c)**(-1/mp.mpf(b)),mp.mpf(p))),c,p
G=np.exp(np.linspace(-1,5,2500));v=[prof(b)[0] for b in G]
for i in range(1,2499):
    if v[i]>v[i-1] and v[i]>=v[i+1]:
        lo,hi=G[i-1],G[i+1]
        for _ in range(80):
            a,b=lo+(hi-lo)*.382,lo+(hi-lo)*.618
            if prof(a)[0]<prof(b)[0]:lo=a
            else:hi=b
        q=prof(lo);print('peak: shape',lo,'scale',100*q[1]**(-1/lo),'p',q[2],'l',q[0],'F(T)',-np.expm1(-q[1]))
print('r/N',12/112,'his place',mp.nstr(full(mp.mpf('12.640382'),mp.mpf('90.047808'),mp.mpf('0.109690')),10))
# groups
def P(d,b):
    k=np.array([q[0] for q in d]);a,x,n=np.array([q[1:] for q in d],float).T
    bs=b*x.max();lL=b*x+np.log(-np.expm1(-b*(x-a))/b)
    def z(m):return np.exp(np.clip(m+lL,-700,700))
    sl=lambda m:(n*np.where(k==0,z(m)/np.expm1(np.clip(z(m),1e-300,700)),np.where(k==1,-z(m),1-z(m)))).sum()
    m=brentq(sl,-b*x.max()-50,200,xtol=1e-13);w=z(m);return (n*np.where(k==0,np.log(-np.expm1(-w)),np.where(k==1,-w,m+b*x-w))).sum()
def pk(gs,G):
    v=np.array([sum(w*P(d,b) for w,d in gs) for b in G]);return [(G[i],v[i]) for i in range(1,len(G)-1) if v[i]>=v[i-1] and v[i]>v[i+1]]
n=4.329566;c,e=1000.,.1
print('three groups',[q[0] for q in pk([((e/c)**j,[(0,0,5*c**j,10),(1,2*c**j,4*c**j,n),(2,0,3*c**j,1)]) for j in range(3)],np.exp(np.linspace(-15,2,1500)))])
print('two groups',pk([(1,[(0,0,.25,100),(1,.1,.2,50),(2,0,.15,10)]),(1,[(0,0,5,10),(1,2,4,5),(2,0,3,1)])],np.exp(np.linspace(-1,4.5,3000))))
