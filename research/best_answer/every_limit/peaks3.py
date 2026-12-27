import numpy as np
from scipy.optimize import minimize_scalar, brentq
ex=lambda a: np.exp(min(a,600.))
def f(y,b,W): # b>0, y = mu + 4b - log b
    na,nr,nf=W; L=ex(y+b)*-np.expm1(-5*b); l=np.log(-np.expm1(-L)) if L>1e-300 else -1e9
    return na*l-nr*ex(y)*-np.expm1(-2*b)+nf*(y+np.log(b)-b-ex(y-b)*-np.expm1(-3*b))
def P(b,W):
    c=-np.log(max(-np.expm1(-2*b),1e-300)); ms=np.linspace(-6,6,49)+c-min(b,0); v=[-f(m,b,W) for m in ms]; k=int(np.argmin(v)); assert 0<k<48,(b,k)
    return -minimize_scalar(lambda m:-f(m,b,W),bounds=(ms[k-1],ms[k+1]),method='bounded',options=dict(xatol=1e-12)).fun
if __name__=='__main__':
    W=lambda nr:(10,nr,1); S=lambda nr:(P(2e-4,W(nr))-P(1e-4,W(nr)))/1e-4
    nr=brentq(S,2,8); print('nr',nr); W=W(nr); P0=P(1e-9,W)
    for c,eps in ((1000,.1),(300,.2)):
        bs=np.exp(np.linspace(np.log(1e-9),np.log(30),3000)); K=3
        v=sum((eps/c)**j*np.array([P(b*c**j,W)-P0 for b in bs]) for j in range(K))
        pk=[k for k in range(1,len(bs)-1) if v[k]>v[k-1] and v[k]>=v[k+1]]; print(c,eps,[(float(bs[k]),float(v[k]),'x scale',[round(float(bs[k]*c**j),3) for j in range(K)]) for k in pk])
    # a small one with two groups, whole numbers
    bs=np.exp(np.linspace(-9,2.5,1200))
    for W in ((10,5,1),):
        for c in (20,25,30):
            for m in (8,10,12,15):
                v=m*np.array([P(b,W) for b in bs])+np.array([P(b*c,W) for b in bs]); e=(m+1)*P(1e-9,W)
                pk=[k for k in range(1,len(bs)-1) if v[k]>v[k-1] and v[k]>=v[k+1]]; dp=[k for k in range(1,len(bs)-1) if v[k]<v[k-1] and v[k]<=v[k+1]]
                print(c,m,[(round(float(bs[k]),4),round(float(v[k]-e),3)) for k in pk],[(round(float(bs[k]),4),round(float(v[k]-e),3)) for k in dp])
