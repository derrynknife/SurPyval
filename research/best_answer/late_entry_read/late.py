"""Theorems 7a to 7d by a likelihood of my own: hazards a/(1+u) and a u/(e^u-1), u = exp(-(a y+b))"""
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import expit
# log S(y): logistic -log(1+e^z); largest value log(1-exp(-u))
def lS(law,z):
    if law=='logistic': return -np.logaddexp(0,z)
    u=np.exp(np.minimum(-z,700.)); return np.where(u<1e-12,-z,np.where(u>1,np.log1p(-np.exp(-u)),np.log(-np.expm1(-u))))
def lf(law,z): return -z-2*np.logaddexp(0,-z) if law=='logistic' else -z-np.exp(np.minimum(-z,700.))
def ll(law,a,b,l,p,c,n):
    zl,zp=a*l+b,a*p+b; return float(np.sum(n*(np.where(c==0,np.log(a)+lf(law,zp),lS(law,zp))-lS(law,zl))))
def st(l,p,c,n):
    d=n[c==0].sum();T=(n*(p-l)).sum();H=d/T;D=lambda a:float((n*(np.exp(-a*l)-np.exp(-a*p))).sum()-(n*np.exp(-a*p))[c==0].sum()); return d,T,H,d*np.log(H)-d,D
def best(law,l,p,c,n,starts=None):
    d,T,H,B,D=st(l,p,c,n); w=(-np.inf,None); m0=l.min()
    for la in np.log(H)+np.array([-.5,0,.4,1,2,3]):
        for m in np.r_[m0-np.array([30,10,3,1,0])/H,np.quantile(p,[0,.3,.6,1])]:
            q=minimize(lambda v:-ll(law,np.exp(v[0]),v[1],l,p,c,n),[la,-np.exp(la)*m],method='Nelder-Mead',options=dict(maxiter=3000,xatol=1e-10,fatol=1e-13))
            if -q.fun>w[0]: w=(-q.fun,(np.exp(q.x[0]),q.x[1]))
    return w
if __name__=='__main__':
    one=lambda *r:[np.array(v,float) for v in zip(*r)]
    l,p,c,n=one((0,.2,0,1),(3,5,0,10)); print('table 1',ll('logistic',2,-10,l,p,c,n),st(l,p,c,n)[3],st(l,p,c,n)[4](st(l,p,c,n)[2]))
    l,p,c,n=one((0,1,0,15),(0,10,1,1)); print('table 2',ll('largest',1.6,-1.6,l,p,c,n),st(l,p,c,n)[3],st(l,p,c,n)[4](st(l,p,c,n)[2]))
    print('7a, logistic, entry at 0: the last age moved through D = 0')
    for base,cc,nn in (([.3,.9,1.6],[0,0,0,0],[1,1,1,1]),([.4,.8,1.5,1.1],[0,0,0,1,0],[1,2,1,3,1])):
        f=lambda t:st(np.zeros(len(cc)),np.r_[base,t],np.array(cc),np.array(nn,float))
        g=lambda t:f(t)[4](f(t)[2]); ts=np.linspace(max(base)+.01,60,4000); v=np.array([g(t) for t in ts]); i=np.nonzero(np.sign(v[1:])!=np.sign(v[:-1]))[0]; t0=brentq(g,ts[i[0]],ts[i[0]+1],xtol=1e-14)
        for t in (t0*.8,t0*.97,t0*1.03,t0*1.2):
            a=(np.zeros(len(cc)),np.r_[base,t],np.array(cc),np.array(nn,float)); B=f(t)[3]; q=best('logistic',*a); print('   last age %.4f  D %+.4f  best found less B %+.3e  at a/H %.3f b %.2f'%(t,g(t),q[0]-B,q[1][0]/f(t)[2],q[1][1]))
    print('random data'); r=np.random.default_rng(7); wrong=0;tot=[0,0];out=0;most=-np.inf;seconds=0;exist=[0,0,0]
    for s in range(260):
        law=['logistic','largest'][s%2]; common=s%4<2; k=int(r.integers(2,7)); l=np.zeros(k) if common else np.round(r.random(k)*2-.5,2); p=l+np.round(r.exponential(size=k)*r.choice([.3,1,3]),2)+.01; c=(r.random(k)<.3)*1; c[0]=0; n=r.choice([1.,2.,.5,3.7],k)
        l0=l-l.min();p0=p-l.min(); y1=p0[c==0].min(); v=p0.max()
        if y1==v: continue
        d,T,H,B,D=st(l0,p0,c,n); DD=D(H); q=best(law,l0,p0,c,n)
        if law=='logistic' and common:
            tot[DD>0]+=1; wrong+=(q[0]>B+1e-9)!=(DD>0) and abs(DD)>1e-3
        if DD<0:
            n1=n[(c==0)&(p0==y1)].sum(); j=int(np.argmax(p0)); ka=min(n1,n[j]/2); de=v-max(l0[j],y1); a2=2*d/(ka*de)*np.log(2*T/ka/de); N=n.sum(); w1=d*DD**2/72/N**3; yb=(n*p0)[c==0].sum()/d
            for _ in range(1500):
                a=H*np.exp(r.normal()*2.5); m=r.normal()*5/H+yb if r.random()<.6 else -np.exp(r.normal()*2+1)/a; b=-a*m; om=np.exp(-b)/(1 if law=='logistic' else 2)
                if H/np.e<=a<=a2 and om>=w1 and m<=yb+1/H: continue
                x=ll(law,a,b,l0,p0,c,n); 
                if np.isfinite(x): out+=1; most=max(most,(x-B))
            exist[1 if q[0]>B+1e-9 else 0]+=1
    print('7a: samples with D<=0, D>0',tot,'disagreeing with a search:',wrong,'| 7c: members outside K',out,'highest less B %.3e'%most,'| D<0: none above B, some above B',exist[:2])
