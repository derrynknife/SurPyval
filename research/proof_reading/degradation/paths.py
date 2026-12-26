import sys,warnings;import numpy as np;from collections import Counter
from surpyval.degradation import ExponentialPath,PowerPath,MichaelisMentenPath,OffsetExponentialPath
from surpyval.degradation._path_proof import path_answer,_Curve
r=np.random.default_rng(int(sys.argv[1]));C=Counter();warnings.simplefilter("ignore");np.seterr(all="ignore")
M=dict(E=ExponentialPath,P=PowerPath,M=MichaelisMentenPath,O=OffsetExponentialPath)
def rss(K,c,x,y):
    c=np.atleast_1d(c)[:,None]
    v={"E":lambda:np.exp(c*x-np.max(c*x,1,keepdims=True)),"P":lambda:np.exp(c*np.log(x)-np.max(c*np.log(x),1,keepdims=True)),"M":lambda:x/(np.exp(c)+x)/np.max(x/(np.exp(c)+x),1,keepdims=True),"O":lambda:np.expm1(c*x-np.max(c*x,1,keepdims=True))}[K]()
    Y=y
    if K=="O": v=v-v.mean(1,keepdims=True);Y=y-y.mean()
    a=(v@Y)/np.sum(v*v,1);return np.sum((Y-a[:,None]*v)**2,1)
for k in range(int(sys.argv[2])):
    K="EPMO"[k%4];n=int(r.integers(3 if K=="O" else 2,9));x=np.sort(r.uniform(.2,10,n));
    if n>3 and r.random()<.3: x[1]=x[0]
    y={0:lambda:r.uniform(.5,5,n),1:lambda:np.exp(.3*x*r.normal())+.1*r.random(n),2:lambda:3*x/(2+x)*np.exp(.1*r.normal(size=n)),3:lambda:1+x*r.uniform(.1,2)*np.exp(.02*r.normal(size=n))}[int(r.integers(0,4))]()
    y=np.maximum(y,.01);u=r.random(4)
    try:p=np.asarray(M[K].fit(x,y),float)
    except Exception as e: C[K,"fit "+type(e).__name__]+=1;continue
    R=np.ptp(np.log(x) if K=="P" else x);g=np.r_[-np.geomspace(1e-7,300,900)[::-1],np.geomspace(1e-7,300,900)]/R if K!="M" else np.linspace(-30,30,2400)
    v=rss(K,g,x,y);j=int(np.nanargmin(v));lo,hi=g[max(j-1,0)],g[min(j+1,len(g)-1)]
    for _ in range(5): h=np.linspace(lo,hi,41);w=rss(K,h,x,y);i=int(np.nanargmin(w));lo,hi=h[max(i-1,0)],h[min(i+1,40)]
    best=min(v[j],w[i]);sz=float(y@y)
    def ask(p,tag):
        a=path_answer(M[K],x,y,p);mine=float(np.sum((y-M[K].path(x,*p))**2));C[K,tag,a.exists,a.reached]+=1
        if a.reached and best>1e-13*sz and n/2*np.log(mine/best)>a.short_by+1e-7: print("FALSE",K,tag,sys.argv[1],k,n/2*np.log(mine/best),a,x,y,p)
        if a.exists and j in(0,len(g)-1) and best<v[j]*(1+1e-9) and K in"MO": print("EXISTS AT EDGE?",K,k,a,g[j]*R)
    ask(p,"fit")
    c=float(np.log(p[1])) if K=="M" and p[1]>0 else float(p[-1])
    for t in range(3):
        cc=c+(1 if u[t]<.5 else -1)*10**(-4+3*u[t])*(1 if K=="M" else 1/R)
        if K=="E":q=[(y@np.exp(cc*x))/np.sum(np.exp(2*cc*x)),cc]
        elif K=="P":q=[(y@x**cc)/np.sum(x**(2*cc)),cc]
        elif K=="M":f=x/(np.exp(cc)+x);q=[(y@f)/(f@f),np.exp(cc)]
        else: continue
        ask(np.array(q),"moved")
    # speed bound, numerically
    cu=_Curve(M[K],x,y);cs=r.uniform(-20,20,200)/(1 if K=="M" else R);h=1e-4/max(R,1)
    A,B=cu.directions(cs),cu.directions(cs+h);t=2*np.arcsin(np.minimum(1,np.linalg.norm(A-B,axis=1)/2))/h
    if np.max(t)>cu.speed*(1+1e-3): print("TOO FAST",K,k,np.max(t),cu.speed)
print({str(a):b for a,b in sorted(C.items(),key=str)})
