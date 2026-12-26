# Offsets: 3. the slope and bend of the profile on a cell against the profile itself inside it, all charts, passed units too; 4. the number of peaks against a fine grid
import numpy as np,time,sys
from surpyval.univariate.parametric.fitters import offset_cells as C,offset_profile as P
from surpyval.utils.enclosures import Iv
np.seterr(all='ignore'); T0=time.time(); b=int(sys.argv[1]); s_=b; res={}; pk=[0,0,0,[]]
def note(k,x,lo,hi,tol,info):
    r=res.setdefault(k,[0,0,0.,None]); r[0]+=1; o=max(lo-x,x-hi)-tol
    if o>0: r[1]+=1
    if o>r[2]: r[2:]=[float(o),info]
def value(R,ch,t,s): return float(P._height(R,ch,float(s),t).mid)
while time.time()-T0<50:
    s_+=1; rng=np.random.default_rng([771,s_]); N=int(rng.choice([3,5,8,15])); nm=['smallest','logistic','normal'][s_%3]
    d=np.sort(np.r_[0,rng.random(N-2)**rng.choice([1,3]),1.]); k=np.zeros(N,int)
    if rng.random()<.5: j=rng.random(N)<.3; j[0]=False; k[j]=1
    if rng.random()<.6: m=int(rng.integers(1,4)); d=np.r_[d,-10.**rng.uniform(-5,.3,m)]; k=np.r_[k,np.ones(m,int)]
    if rng.random()<.3: d=np.r_[d,rng.random(2)*.9+.05]; k=np.r_[k,-1,-1]
    n=rng.integers(1,5,len(d)).astype(float); R=C._Rows(nm,Iv(d),Iv(n),k); f=k==0
    if np.sum(d[f]>0)<1: continue
    mean,sd=d[f].mean(),d[f].std()+.05
    for ch,cname in ((C._Far,'far'),(C._Near,'near'),(C._Corner,'corner')):
        t0=np.array([[-mean/sd,1/sd]]) if ch is C._Far else np.array([[0.,1.]])
        for w in range(3):
            if ch is C._Far: lo=rng.random()*.95; hi=min(1,lo+10.**rng.uniform(-3,-1))
            elif ch is C._Near: lo=rng.uniform(0,9); hi=lo+10.**rng.uniform(-3,-.3)
            else: lo=0.; hi=1/(rng.uniform(0,20)+max(4,-np.log(.99e-3*np.min(np.abs(d[d!=0])))))
            mid=.5*(lo+hi); 
            try: t=C._solved(R,ch,t0,np.array([mid]))
            except np.linalg.LinAlgError: continue
            if not np.all(np.isfinite(t)): continue
            X=C._cells(R,ch,np.array([lo]),np.array([hi]),t)
            if not X.ok[0]: continue
            passed=ch.reached(R.d,np.array([lo]),np.array([hi]))[1] is not None
            for u in rng.random(3):
                s=lo+(hi-lo)*(.02+.96*u)
                q=C._solved(R,ch,t,np.array([s])); A=C._point(R,ch,q,np.array([s])); g=float(A.slope.mid[0])
                if not np.isfinite(g): continue
                e=1e-6*(1+abs(g)) ; note((cname,'slope','passed' if passed else ''),g,X.slope[0][0],X.slope[1][0],e*.01,(s_,lo,hi,s))
                if not passed:
                    M=np.array([[A.M[0].mid[0],A.M[1].mid[0]],[A.M[1].mid[0],A.M[2].mid[0]]]); h=1e-4*(hi-lo); ss=np.array([s-h,s+h]); q2=C._solved(R,ch,np.r_[q,q],ss); B=C._point(R,ch,q2,ss).slope.mid; c=(B[1]-B[0])/(2*h); note((cname,'bend',''),c,X.bend[0][0],X.bend[1][0],1e-5*(1+abs(c))+1e-10/h,(s_,lo,hi,s))
    if s_%2==0:
        V=None
        try: V=P._cover(R)
        except np.linalg.LinAlgError: pass
        pk[0]+=1
        if V is None: pk[1]+=1
        else:
            m=sum(o.peak for o in V[0]); S=np.linspace(0,1,1501)[1:]; Q=np.linspace(0,14,2500)[1:]
            tt=C._solved(R,C._Far,np.repeat([[-mean/sd,1/sd]],len(S),0),S); g=C._point(R,C._Far,tt,S).slope.mid; tq=C._solved(R,C._Near,np.repeat([[0.,1.]],len(Q),0),Q); g2=C._point(R,C._Near,tq,Q).slope.mid; G=np.sign(np.r_[g,g2]); G=G[np.isfinite(G)&(G!=0)]; found=int(np.sum((G[:-1]>0)&(G[1:]<0)))
            pk[2]+=1
            if found>m: pk[3].append((s_,m,found))
for k in res: print(k,'tried %d outside %d by up to %.2e %s'%tuple(res[k]))
print('data',b,s_,'covers tried',pk[0],'open',pk[1],'settled',pk[2],'grid finds more peaks',pk[3][:6])
