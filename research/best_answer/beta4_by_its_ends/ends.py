"""Beta4, exact failures: the surface over the two ends, each point exact."""
import numpy as np
from scipy.special import digamma as ps, polygamma, gammaln, zeta
tri=lambda x: zeta(2,x)
def inner(s,t,it=60):
    """shapes with E log y = s, E log(1-y) = t (arrays), by Newton in the logs"""
    s,t=np.broadcast_arrays(np.asarray(s,float),np.asarray(t,float))
    G1,G2=np.exp(s),np.exp(t); d=np.maximum(1-G1-G2,1e-300)
    a=.5+G1/(2*d); b=.5+G2/(2*d)         # the usual start (large shapes exact)
    small=(a<1)|(b<1)
    for k in range(it):
        c=tri(a+b); fa=s-ps(a)+ps(a+b); fb=t-ps(b)+ps(a+b)
        A=tri(a)-c;B=tri(b)-c; D=A*B-c*c
        da=(B*fa+c*fb)/D; db=(A*fb+c*fa)/D
        r=np.minimum(1,.9/np.maximum(np.maximum(-da/a,-db/b),1e-9)); r=np.where(r>0,r,1)
        a=a+r*da;b=b+r*db
        if np.max(np.abs(da)/a+np.abs(db)/b)<1e-11: break
    return a,b
def surface(x,a,b):
    """log-likelihood / n, slopes / n, and shapes; a, b arrays"""
    a=np.asarray(a,float)[...,None];b=np.asarray(b,float)[...,None]
    w=(b-a)[...,0];u=x-a;v=b-x
    A=np.log(u).mean(-1);B=np.log(v).mean(-1);W=np.log(w)
    al,be=inner(A-W,B-W)
    L=(al-1)*(A-W)+(be-1)*(B-W)-gammaln(al)-gammaln(be)+gammaln(al+be)-W
    ga=-(al-1)*(1/u).mean(-1)+(al+be-1)/w; gb=(be-1)*(1/v).mean(-1)-(al+be-1)/w
    return L,ga,gb,al,be
def grid(x,k=40):
    lo,hi=x.min(),x.max();R=hi-lo
    d=R*np.geomspace(1e-4,1e3,k)
    a=lo-d;b=hi+d
    return a[:,None]*np.ones(k),b*np.ones((k,1)),d
