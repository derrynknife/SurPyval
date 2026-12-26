"""Fits put on a lower peak must not be called proven (small counts, each system its own late or early watch)."""
import sys
from trial import *
from collections import Counter
r=np.random.default_rng(int(sys.argv[1]));C=Counter();t0=time.time()
Q=np.linspace(-3,3,121)
def fast(nm,s,rows):
    a,b,n=(np.array([x[i] for x in rows],float) for i in (1,2,3));s=s[:,None]
    G={"YA":lambda t:-(1+s*t)*np.exp(-s*t),"RA":lambda t:-np.exp(-s*t*t/2),"GO":lambda t:-np.exp(-s*t),"MO":lambda t:np.log1p(s*t),"PL":lambda t:t**s,"CL":lambda t:np.exp(s*t)}[nm]
    with np.errstate(all="ignore"):
        d=G(b)-G(a);return np.sum(np.where(n>0,n*np.log(np.where(n>0,d,1)),0),1)-n.sum()*np.log(d.sum(1))
for k in range(int(sys.argv[2])):
    nm=["GO","YA","RA","MO","PL","CL"][k%6];rows=[]
    for i in range(int(r.integers(2,5))):
        a=0. if r.random()<.5 else 5*r.random();c=np.sort(r.random(int(r.integers(0,3))))
        L=r.exponential(5)+.3
        for z in np.r_[c,1.]:
            b=rows[-1][2] if rows and rows[-1][0]==i else a
            e=a+L*z; rows.append((i,float(b),float(e),int(r.poisson(r.choice([0,2,10])))))
    if sum(x[3] for x in rows)==0: continue
    u=1/max(x[2] for x in rows);u=u*u if nm=="RA" else 1. if nm=="PL" else u
    s=np.r_[-u*10**Q[::-1],u*10**Q] if nm=="CL" else u*10**Q
    v=fast(nm,s,rows);p=[j for j in range(1,len(v)-1) if v[j]>v[j-1] and v[j]>v[j+1]]
    if len(p)<2: continue
    q=[]
    for j in p:
        lo,hi=M(float(s[j-1])),M(float(s[j+1]))
        for _ in range(60):
            x,y=lo+(hi-lo)/3,hi-(hi-lo)/3
            if P(nm,x,rows)<P(nm,y,rows): lo=x
            else: hi=y
        q.append((P(nm,lo,rows),lo))
    top=max(q)[0];d=data(rows);C[nm,"two peaks"]+=1
    for w,x in q:
        if top-w>2e-6:
            g,better=prove_shape(F[nm],d,P_params(nm,x,rows));C["lower peaks"]+=1
            C["better curve given"]+=better is not None
            if g is not None: print("LOWER PEAK PROVEN",nm,k,mp.nstr(top-w,5),g,rows)
print(dict(C),round(time.time()-t0))
