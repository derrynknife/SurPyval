# units inspected: has_maximum against the page's definitions, written as programmes of my own; and its time
import numpy as np,time,sys
from scipy.optimize import linprog
from surpyval.univariate.regression.frailty import _inspected_existence as I
def atoms(low,high,Z,shaped):
    row=lambda i,a:np.r_[1.,[np.log(a)] if shaped else [],Z[i]]; F,A,Rf=[],[],[]
    for i in range(len(low)):
        if low[i]==high[i]: F.append((i,row(i,low[i])))
        else:
            if low[i]>0: A.append((i,row(i,low[i])))
            if high[i]<np.inf: Rf.append((i,row(i,high[i])))
    return F,A,Rf
def separates(low,high,Z,shaped): # v.y=0 failures, <=0 floors, >=0 roofs, shape not falling, one strict
    F,A,R=atoms(low,high,Z,shaped); p=1+shaped+Z.shape[1]; ub=[y for _,y in A]+[-y for _,y in R]; eq=[y for _,y in F]; c=np.zeros(p)
    for y in ub: c=c+y
    if shaped and F: c[1]-=1
    b=[(-1,1)]*p
    if shaped: b[1]=(0,1)
    r=linprog(c,np.array(ub) if ub else None,np.zeros(len(ub)) if ub else None,np.array(eq) if eq else None,np.zeros(len(eq)) if eq else None,b); return -r.fun>1e-7
def gathers(low,high,Z,inv,shaped):
    F,A,R=atoms(low,high,Z,shaped); p=shaped+Z.shape[1]; gF,gA,gR=({g:[y[1:] for i,y in Q if inv[i]==g] for g in set(inv)} for Q in (F,A,R)); ub,eq,out=[],[],[]
    if p==0: return False
    held=[g for g in set(inv) if gF[g] or (gA[g] and gR[g])]
    for g in held:
        ys=gF[g]+gA[g]+gR[g]; out+=[y-ys[0] for y in ys[1:]]
        eq+=[y-gF[g][0] for y in gF[g][1:]]
        for a in gA[g]: ub+=[a-r for r in (gF[g][:1] or gR[g])]
        if gF[g]: ub+=[gF[g][0]-r for r in gR[g]]
        if gF[g]: pass
    if shaped: out.append(np.eye(p)[0])
    b=[(-1,1)]*p
    if shaped: b[0]=(0,1)
    for a in out:
        for s in (1,-1):
            r=linprog(-s*a,np.array(ub) if ub else None,np.zeros(len(ub)) if ub else None,np.array(eq) if eq else None,np.zeros(len(eq)) if eq else None,b)
            if r.status==0 and -r.fun>1e-7: return True
    return False
T0=time.time(); n={}; bad=[]; s=0
while time.time()-T0<45:
    s+=1; rng=np.random.default_rng([6161,s]); G=int(rng.integers(1,6)); N=int(rng.integers(2,13)); inv=np.unique(rng.integers(0,G,N),return_inverse=True)[1]; k=int(rng.integers(0,3)); Z=rng.integers(-1,3,(N,k)).astype(float); Z=Z[:,I._own_columns(Z,np.zeros(N,int))]
    kd=rng.choice([0,1,-1,2],N,p=rng.choice([[.3,.3,.1,.3],[0,.3,.3,.4],[.1,0,0,.9]])); at=rng.integers(1,7,N).astype(float); low=np.where(kd==-1,0.,at); high=np.where(kd==1,np.inf,np.where(kd==2,at+rng.integers(1,4,N),at)); x=np.column_stack([np.where(kd==-1,high,low),np.where(kd==1,low,high)])
    for shaped in (True,False):
        for fam in ('gamma','inverse_gaussian'):
            e,why,th=I.has_maximum(x,kd,np.ones(N),Z,inv,shaped,fam); S=separates(low,high,Z,shaped); key=(e,th,'separates' if S else ''); n[key]=n.get(key,0)+1
            if (e is False)!=(S) and e is not None or (e is True and S): bad.append((s,shaped,fam,e,th,S))
            if th==17 and gathers(low,high,Z,inv,shaped): bad.append((s,shaped,'gathers but 17'))
            if e is None and not S and th==0 and fam=='gamma' and not gathers(low,high,Z,inv,shaped): n[('None though nothing gathers',why[:60])]=n.get(('None though nothing gathers',why[:60]),0)+1
print(s,n,'WRONG',bad[:5],len(bad))
for N,G in ((100,20),(400,60)):
    rng=np.random.default_rng(N); inv=rng.integers(0,G,N); Z=rng.normal(size=(N,3)).round(3); lo=np.floor(10*rng.weibull(1.5,N)); x=np.column_stack([lo,lo+1]); kd=np.where(lo==0,-1,2); x[lo==0,0]=1; t=time.time(); r=I.has_maximum(x,kd,np.ones(N),Z,np.unique(inv,return_inverse=True)[1],True,'gamma'); print('rows',N,'groups',G,'time',round(time.time()-t,2),r)
