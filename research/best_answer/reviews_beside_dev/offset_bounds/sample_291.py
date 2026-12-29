import sys; sys.argv=['x']; sys.path.insert(0,'ob'); import warnings; warnings.simplefilter('ignore'); from ref import *; from run import case
nm,D,kw,r,u=case(291); M=D.fit(offset=True,**kw); xl,xr=kw['xl'],kw['xr']; f1=xl[xl==xr].min(); np.seterr(all='ignore')
lo,hi=xl/u,xr/u; c=np.where(lo==hi,0,np.where(np.isinf(hi),1,2)); DD=(lo,np.where(c==2,hi,lo),c,np.ones(len(lo)))
def pk(th):
    N=D.from_params([th[1],th[2]],gamma=th[0]); s=np.where(np.isinf(xr),0,N.sf(np.where(np.isinf(xr),xl,xr))); return -np.sum(np.log(np.where(xl==xr,N.df(xl),N.sf(xl)-s)))
def rf(th): return float(nll(nm,DD,th[0]/u,-np.log(th[1]/u)*th[2],th[2]))
p=np.r_[M.gamma,M.params]; print('data kind c',c,'k',M.k if hasattr(M,'k') else '')
print('fit',p,'pk',pk(p),'M',M.neg_ll(),'ref',rf(p)); 
rng=np.random.default_rng(0)
from scipy.optimize import minimize
for Q in(q*u for q in(-11.2147,-11.19,-11.182,-11.18)):
    def th(w): g=f1-u*np.exp(w[0]); b=np.exp(w[1]); return np.array([g,(Q-g)/np.log(2)**(1/b),b])
    for nmf,F in(('pk',pk),('ref',rf)):
        o=min((minimize(lambda w:min(np.nan_to_num(F(th(w)),nan=1e9),1e9),[a,b],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=3000)) for a in(0,.8,1.5,3) for b in(.5,1.2,2)),key=lambda y:y.fun); print(Q/u,nmf,'dev',2*(o.fun-F(p)),'gap',np.exp(o.x[0]),'shape',np.exp(o.x[1]),'other at it',2*((rf if F is pk else pk)(th(o.x))-(rf if F is pk else pk)(p)))
