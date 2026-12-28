"""_of_two_states against my own exact numbers (mpmath): element by element, rates from 1e-300 to 1e300, close ones at every size."""
import numpy as np,mpmath as mp; from surpyval.multistate._forward import _of_two_states as F,_SERIES; mp.mp.dps=80
r=np.random.default_rng(3); frm,to=np.array([0,1,0,1]),np.array([1,0,2,2])
def exact(a,b,p,q):
    a,b,p,q=map(mp.mpf,(a,b,p,q)); mp.mp.dps=1300
    x=((b+q)-(a+p))/2; R=mp.sqrt(x*x+a*b); m=(a+p+b+q)/2; det=a*q+p*(b+q); v=m+R; u=det/v
    phi=lambda z:mp.mpf(1) if z==0 else -mp.expm1(-z)/z
    if R==0: e=mp.exp(-m); de=e; dp=(phi(m)-mp.exp(-m))/m if m else mp.mpf(.5); f1=f2=phi(m); e1=e2=e; up=dn=mp.mpf(.5)
    else: e1,e2=mp.exp(-u),mp.exp(-v); de=(e1-e2)/(2*R); f1,f2=phi(u),phi(v); dp=(f1-f2)/(2*R); up=(R+x)/(2*R); dn=(R-x)/(2*R)
    return [[e1*up+e2*dn,a*de,p*(f1*up+f2*dn)+q*a*dp],[b*de,e1*dn+e2*up,q*(f1*dn+f2*up)+p*b*dp]]
kinds={"any size":0,"moderate":1,"close, any size":2,"one way, close":3}; 
for nm,k in kinds.items():
    A=[]
    for _ in range(1500 if k!=0 else 500):
        if k==0: v=10.**r.uniform(-300,299,4)*(r.random(4)<.85)
        elif k==1: v=np.exp(r.normal(size=4)*3)*(r.random(4)<.85)
        elif k==2: s=10.**r.uniform(-1,14); v=s*np.array([10.**r.uniform(-18,0),10.**r.uniform(-18,0),1,1+r.choice([-1,1])*10.**r.uniform(-16,-1)]); v=v[[0,1,2,3]]
        else: s=10.**r.uniform(-1,14); v=np.array([s,0. if r.random()<.5 else 10.**r.uniform(-20,0)/s,0.,s*(1+10.**r.uniform(-16,-1))])
        if .5*v.sum()>_SERIES: A.append(v)
    A=np.array(A); O=np.zeros((len(A),3,3)); O[:,0,1],O[:,1,0],O[:,0,2],O[:,1,2]=A.T; O[:,0,0]=-(A[:,0]+A[:,2]); O[:,1,1]=-(A[:,1]+A[:,3])
    G=F(O,frm,to); w=[]
    for v,g in zip(A,G):
        E=exact(*v)
        for i in(0,1):
            for j in range(3):
                e=E[i][j]; 
                if e<mp.mpf(10)**-300: 
                    if g[i,j]>1e-290: w.append((9.,v.tolist(),i,j,float(g[i,j]),0.))
                    continue
                w.append((float(abs(g[i,j]-e)/e),v.tolist(),i,j,float(g[i,j]),float(e)))
    w.sort(key=lambda z:-z[0]); print(nm,len(A),"worst",*w[:3],"share over 1e-12: %.4f"%np.mean([z[0]>1e-12 for z in w]),"row sum off",np.abs(G.sum(2)-1).max())
