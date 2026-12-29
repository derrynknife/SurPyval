import numpy as np; from scipy.optimize import minimize
x=np.array([.1,1,9,10,10]);Z=np.array([1,0,0,0,1.]);n=np.array([4,1,2,2,1.])
def L(s,t,b): h=s*t*(x/10)**s/x+b*Z; H=t*(x/10)**s+x*b*Z; return np.sum(n*np.log(h))-np.sum(n*H) if h.min()>0 and H.min()>=0 else -1e9
def best(s): 
    r=max((minimize(lambda q:-L(s,np.exp(q[0]),q[1]),z,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12,maxiter=9000)) for z in([0,0],[.5,.2],[-1,.5],[1,-.01])),key=lambda r:-r.fun); return -r.fun,np.exp(r.x[0]),r.x[1]
for s in(.4,.5,.6,.75,.9,1,1.2,1.5,2,2.35,2.5,3): print(s,best(s))
