"""As beat.py, for the Gompertz (b of any sign). Seeds 83000 + s."""
import sys,numpy as np; from scipy.optimize import minimize; from ceiling import Rows; from math import inf
np.seterr(all="ignore")
def cum(b,x,y): # int_x^y e^{bt}dt, y may be inf
    f=np.where(np.abs(b)<1e-7,np.where(np.isinf(y),np.inf,(np.where(np.isinf(y),0,y)-x)*np.exp(b*x)),np.exp(b*x)*np.where(np.isinf(y),np.where(b>0,np.inf,-1/b),np.expm1(b*np.where(np.isinf(y),0,y-x))/b)); return f
def ll(P,A,E,L,R,n):
    b=P[:,1:2]; k=np.exp(P[:,:1]); ex=A==E; h=lambda z: np.log(-np.expm1(-z)); z=lambda x,y: np.where(x==y,0,k*cum(b,x,y))
    v=-z(L,A)*1.; v=np.where(np.isinf(E)&~ex, -z(L,A)+np.where(np.isinf(R),np.log(1-0*b) ,h(z(A,R))), v); 
    v=np.where(ex,-z(L,A)+P[:,:1]+b*A,np.where(np.isinf(E),v,-z(L,A)+h(z(A,E))))-np.where(np.isinf(R),0*b+NEV(k,b,L),h(z(L,R))); v=(n*v).sum(1); return np.where(np.isfinite(v),v,-1e12)
NEV=lambda k,b,L: 0*L
def sample(s):
    r=np.random.default_rng(83000+s); m=int(r.integers(2,9)); W=[]
    while len(W)<m:
        k=r.integers(0,4); u=float(r.integers(1,30)); v=u+float(r.integers(1,20)); l=float(r.choice([0,0,1,3,8])); q=float(r.choice([inf,inf,40,60]))
        a,e={0:(u,u),1:(u,q),2:(l,u),3:(u,v)}[int(k)]
        if (l<u<=q if k in(0,2) else l<=u<q if k==1 else l<=u and v<=q): W.append((a,e,l,q,int(r.integers(1,9))))
    return [np.array(x,float) for x in zip(*W)]
C={}
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    A,E,L,R,n=sample(s); k=~((A==L)&(E==R))
    if not k.any(): continue
    A,E,L,R,n=[x[k] for x in (A,E,L,R,n)]; rows=Rows.on_curve(A,E,L,R,n,signs=True); b,phi,val,h=rows.best_found(); ok,pc,rd,why=rows.prove(value=val,limit=6000); low=rows.prove(value=val-1e-3,limit=6000)[0]
    g=np.stack(np.meshgrid(np.linspace(-60,5,200),np.linspace(-1.5,1.5,121)),-1).reshape(-1,2); v=ll(g,A,E,L,R,n); top=-1e99; arg=None
    for i in np.argsort(-v)[:3].tolist()+[int(np.argmax(np.where(np.abs(g[:,1]-z)<.06,v,-1e13))) for z in (-1,-.4,-.1,0,.1,.4,1)]:
        o=minimize(lambda p:-ll(p[None],A,E,L,R,n)[0],g[i],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=3000)); 
        if -o.fun>top: top,arg=-o.fun,o.x
    C[ok,low]=C.get((ok,low),0)+1
    if ok and abs(top-val)>1e-6 or low and ok: print("CHECK",s,val,top,b,arg,pc,low,flush=True)
    if not ok: print("not",s,round(val,5),round(top,5),"b",round(b,4),why,flush=True)
print(C)
