import sys,collections,time
from common import *
from surpyval.recurrent import ChangePoint,GoelOkumoto,CoxLewis
from surpyval.recurrent.parametric._change_point_proof import prove_change
from surpyval.utils.recurrent_utils import handle_xicn
from surpyval.utils.no_maximum import NoFiniteMaximumError
name=sys.argv[1]; Base=dict(GO=GoelOkumoto,CL=CoxLewis)[name]
rng=np.random.default_rng(int(sys.argv[2])); r=collections.Counter(); t0=time.time()
def prof(x,s,T,tau,b,c):     # rate exp(-Theta), Theta' = b before, c after; b,c of one sign (either, for CoxLewis)
    n=len(x); k=x<=tau
    v1=b*(tau-s); v2=c*(T-tau)
    I=lambda z,L: L*np.where(np.abs(z)<1e-9,1-z/2,-np.expm1(-z)/np.where(z==0,1,z))
    # events expected per a: b-integral is exp(-..) with the model's own weight: rate = b exp(-theta) before, c exp(-theta) after
    total=(-np.expm1(-(v1+v2)))
    if not total*np.sign(b)>0: return -np.inf
    lr=np.where(k,np.log(abs(b))-b*(x-s),np.log(abs(c))-v1-c*(x-tau))
    return lr.sum()-n*np.log(abs(total))+n*np.log(n)-n
while time.time()-t0<float(sys.argv[3]):
    n=int(rng.integers(6,16)); T=float(rng.choice([1.,50.])); s=float(rng.choice([0.,0.,.3*T]))
    x=np.sort(rng.random(n)**rng.choice([.5,1,2])); 
    if rng.random()<.5: x=np.sort(np.r_[rng.random(n//2)*.4,.4+.6*rng.random(n-n//2)**2])
    x=np.round(s+(T-s)*x,int(rng.choice([2,5])))
    x=np.sort(x); x=x[(x>s)&(x<=T)]
    if len(np.unique(x))<6: continue
    end=T if rng.random()<.7 else x[-1]
    a=dict(x=list(x)+([end] if end>x[-1] else []),c=[0]*len(x)+([1] if end>x[-1] else []),tl=[s]*(len(x)+(end>x[-1])),i=[0]*(len(x)+(end>x[-1])))
    r["samples"]+=1
    try: m=ChangePoint(Base).fit(**a)
    except (NoFiniteMaximumError,ValueError) as e: r["refused "+str(e)[:50]]+=1; continue
    tau=m.change_point["tau"]; r[m.maximum]+=1; ratio=m.params[-1]
    b=m.params[1] if name=="GO" else -m.params[1]
    here=-m.neg_ll(); mine=prof(x,s,end,tau,b,b*ratio)
    if not abs(mine-here)<1e-5*(1+abs(here)): r["ll differs"]+=1; print("LL",mine,here,tau,m.params,a,flush=True)
    # every time allowed: at least 3 failures on each side, by a grid and the ends, and a search in (b,c)
    cand=np.asarray(m.change_point["candidates"]); ok=[]
    u=np.unique(x)
    taus=np.unique(np.r_[u,np.nextafter(u,0),rng.uniform(u[0],u[-1],25)]); taus=[t for t in taus if min((x<=t).sum(),(x>t).sum())>=3 and cand.min()-1e-12<=t<=cand.max()+1e-12]
    best=(-np.inf,)
    signs=(1,) if name=="GO" else (1,-1)
    g=np.geomspace(1e-3,60,24)/(end-s)
    for t in taus:
        for sg in signs:
            B,Cc=np.meshgrid(g,g); 
            V=[prof(x,s,end,t,sg*p,sg*q) for p,q in zip(B.ravel(),Cc.ravel())]; k=int(np.argmax(V))
            if V[k]>best[0]: best=(V[k],t,sg,B.ravel()[k],Cc.ravel()[k])
    top=[]
    for t in {best[1],tau}:
        q=minimize(lambda z:-prof(x,s,end,t,best[2]*np.exp(z[0]),best[2]*np.exp(z[1])),np.log(best[3:]),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12)); top.append(-q.fun)
    if max(top)>here+1.2e-6: r["beaten "+m.maximum]+=1; print("BEATEN",m.maximum,m.maximum_gap,max(top)-here,best,tau,m.params,a,flush=True)
    if m.maximum=="verified":
        d=handle_xicn(**a); 
        from surpyval.recurrent.parametric.clocks import ChangeTimes
        S=ChangeTimes(Base,d,m.params[:-1],m.params)
        for short in (1.6e-6,1e-5):
            g2=prove_change(Base,d,here-short,S.stretches)
            r["moved"]+=1
            if g2[0] is not None: r["FALSE"]+=1; print("FALSE",g2,a)
print(name,dict(r))
