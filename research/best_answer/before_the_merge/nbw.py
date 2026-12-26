import importlib.util,numpy as np,surpyval as sp,warnings
from scipy.stats import nbinom,poisson; from scipy.optimize import minimize
warnings.simplefilter('ignore'); s=importlib.util.spec_from_file_location('k','cn.py'); K=importlib.util.module_from_spec(s); s.loader.exec_module(K)
for n,f,g in K.cases():
    if n.split()[0]=='428': break
D,kw=f.__defaults__; m=f(); print(n,m.maximum,m.params,-m.neg_ll()); print(kw)
x,w=kw['x'],kw['w']; c=kw.get('c',0*x); k=x-1; print(-m.neg_ll()*len(x)/w.sum())
L=lambda d,ds:np.sum(w*np.where(c==0,d,ds))
mu=minimize(lambda a:-L(poisson.logpmf(k,np.exp(a[0])),poisson.logsf(k,np.exp(a[0]))),[1.],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12)); print('Poisson',np.exp(mu.x),-mu.fun)
for r in (.5,1,3,5.8369,10,30,100,1e3,1e5):
    q=minimize(lambda a:-L(nbinom.logpmf(k,r,1/(1+np.exp(-a[0]))),nbinom.logsf(k,r,1/(1+np.exp(-a[0])))),[np.log(r/4)],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12)); print(r,-q.fun)
