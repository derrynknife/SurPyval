"""Six places of Gauss on pieces of h spreads of exp(-P): the worst error of a piece over the largest of the integrand near it."""
import mpmath as mp,numpy as np; mp.mp.dps=40; X,W=np.polynomial.legendre.leggauss(6); 
X=[mp.findroot(lambda t:mp.legendre(6,t),mp.mpf(x)) for x in X]; W=[2/((1-x*x)*mp.diff(lambda t:mp.legendre(6,t),x)**2) for x in X]
for h in(.125,.25,.5,1):
    o=[]
    for k in(.01,.3,1,10,1e4,1e8):
        k=mp.mpf(k); P=lambda w:k*(mp.expm1(w)-w); m=0
        for z in np.linspace(-6,6,25):
            sd=1/mp.sqrt(k); w0=mp.mpf(float(z))*sd if k>=1 else mp.mpf(float(z))/2/sd*.0+mp.mpf(float(z)); q=mp.mpf(h)/mp.sqrt(max(k*mp.exp(w0),mp.mpf(1)))
            g=lambda v:mp.exp(-P(v)); a,b=w0,w0+q; G=sum(wi*g((a+b)/2+(b-a)/2*x) for x,wi in zip(X,W))*(b-a)/2; T=mp.quad(g,[a,b]); m=max(m,abs(G/T-1))
        o.append(mp.nstr(m,2))
    print("piece",h,"spreads: relative error at k=.01,.3,1,10,1e4,1e8",o)
