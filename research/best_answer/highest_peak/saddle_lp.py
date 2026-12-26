import numpy as np,sys
from scipy.optimize import linprog
from scipy.special import erfcx,expit
np.seterr(all='ignore')
law=sys.argv[1]
def H(z):
    if law=='normal': return np.sqrt(2/np.pi)/erfcx(z/np.sqrt(2))
    if law=='logistic': return expit(z)
    if law=='smallest': return np.exp(z)
    u=np.exp(-z); return np.where(u<1e-12,1.,u/np.expm1(u))
def kS(z): # -(log S)''=H'
    h=H(z)
    if law=='normal': return h*(h-z)
    if law=='logistic': return h*(1-h)
    if law=='smallest': return h
    u=np.exp(-z); return h*(h-1+u)
rho={'normal':lambda z:-z,'logistic':lambda z:-np.tanh(z/2),'largest':lambda z:np.exp(-z)-1,'smallest':lambda z:1-np.exp(z)}[law]
kg={'normal':lambda z:1+0*z,'logistic':lambda z:2*expit(z)*expit(-z),'largest':lambda z:np.exp(-z),'smallest':lambda z:np.exp(z)}[law]
lo,hi={'normal':(-6,8),'logistic':(-15,25),'largest':(-3.2,30),'smallest':(-20,3)}[law]
g=np.unique(np.concatenate([np.linspace(lo,hi,90),np.linspace(-3,4,50)])); g=g[(g>=lo)&(g<=hi)]
L,X=np.meshgrid(np.r_[-np.inf,g],g,indexing='ij'); k=X>=L; L,X=L[k],X[k]; nl=np.isinf(L); l=np.where(nl,0,L)
Hl,Kl=np.where(nl,0,H(l)),np.where(nl,0,kS(l))
def cols(v):
    dx,dl=v[0]*X+v[1],v[0]*l+v[1]
    f=(-v[0]**2-kg(X)*dx**2+Kl*dl**2, 1+rho(X)*X+Hl*l, rho(X)+Hl)
    r=(-kS(X)*dx**2+Kl*dl**2, -H(X)*X+Hl*l, -H(X)+Hl)
    return [np.concatenate([a,b]) for a,b in zip(f,r)]
best=(-9,)
for t in np.linspace(0,np.pi,int(sys.argv[2]) if len(sys.argv)>2 else 61)[:-1]:
    for sc in(1.,):
        v=(np.sin(t),np.cos(t)); q,ga,gb=cols(v); s=1+np.abs(q)+np.abs(ga)+np.abs(gb)
        r=linprog(-q/s,A_eq=np.array([ga/s,gb/s,np.ones(len(s))]),b_eq=[0,0,1],bounds=(0,None),method='highs')
        if r.status==0 and -r.fun>best[0]:
            i=np.flatnonzero(r.x>1e-9); m=len(X); best=(-r.fun,t,[(('F' if j<m else 'R'),float(L[j%m]),float(X[j%m]),float(r.x[j]/s[j])) for j in i])
print(law,best)
