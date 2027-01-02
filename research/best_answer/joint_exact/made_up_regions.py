import numpy as np,surpyval.univariate.joint._newton as N
class S:
    def __init__(s,r): s.w_hat=np.zeros(2); s.a=r.uniform(0,.5),r.uniform(.5,2),r.uniform(0,6.28); s.edges={}
    def val(s,z): w,q,t=s.a; return .5*(z@z)*(1+w*np.sin(q*z[0]+t)*np.sin(q*z[1]))
    def F(s,z): s.kept=(z.tobytes(),0,0,type("K",(),{"grid":0.})); return float(s.val(z))
    def slope(s,z): h=1e-6; return np.array([(s.val(z+e)-s.val(z-e))/(2*h) for e in h*np.eye(2)])
    around=N.Space.around; bend=N.Space.bend
class P:
    def __init__(s,d): s.d=d
    def __call__(s,z): return float(s.d@z)
    def slope(s,z): return s.d
    def bend(s,z,h): return np.zeros((2,2))
from collections import Counter
C=Counter(); th=np.linspace(0,2*np.pi,2881)
for k in range(700):
    r=np.random.default_rng([777,k]); s=S(r); a=r.uniform(0,6.28); p=P(np.array([np.cos(a),np.sin(a)])); c=1.92
    # star region from 0: first exit along rays
    D=np.array([np.cos(th),np.sin(th)]).T; R=np.linspace(0,8,1601); best=-9
    X=D[:,None]*R[None,:,None]; w,q,t=s.a; V=.5*(X**2).sum(-1)*(1+w*np.sin(q*X[...,0]+t)*np.sin(q*X[...,1])); i=np.argmax(V>c,1); true=max(R[i-1]*(D@p.d))
    try: v,z=N.end(s,p,2*c); C["short" if v<true-.02 else "right"]+=1
    except N.NotFound: C["left"]+=1
print(C)
