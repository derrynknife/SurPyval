# rows with no window, one open end or two: every law found beside a member on the way to it, by 50-digit integrals; and labels. seeds first
import sys,time,collections,warnings; src=open("../gg5.py").read(); PART=sys.argv[1]; sys.argv=["x","gg","0","0",PART]; exec(src[:src.index("if len(sys.argv)>3")])
import surpyval as sp; from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W; D=sp.GeneralizedGamma
import signal
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
C=collections.Counter(); bad=[]; mx=0; end=time.time()+400
for s in range(10**6):
    if time.time()>end: break
    r=np.random.default_rng([157,3*s+int(sys.argv[4])]); n=int(r.integers(4,14)); k=int(r.integers(1,14)); lo,hi=2.,30.; y=np.exp(r.normal(2,r.choice([.3,.7]),400)) if r.random()<.6 else np.exp(r.uniform(.7,3.4,400)); y=np.round(y[(y>lo+.01)&(y<hi-.01)][:n],2); n=len(y); at=np.round(np.exp(r.normal(2,.6,k)),2); c=r.choice([1,-1,2],k,p=[[.5,.5,0],[1,0,0],[0,1,0],[.45,.45,.1]][int(r.integers(4))]); wt=r.integers(1,4,n+k)
    t=np.r_[np.c_[np.full(n,lo),np.full(n,hi)],np.c_[np.where(r.random(k)<.25,at*.5,-np.inf),np.where(r.random(k)<.25,at*2.5,np.inf)]]; x=np.r_[np.c_[y,y],np.c_[at,np.where(c==2,at*1.5,at)]]; kw=dict(c=np.r_[np.zeros(n,int),c],t=t,n=wt)
    G.data=lambda q: (x,kw,0)
    try: d=sp.SurpyvalData(x if (kw["c"]==2).any() else x[:,0],**kw)
    except Exception: C["data refused"]+=1; continue
    law=W.best_law(D,d)
    if law is None: C["no law"]+=1; continue
    m=W.member_beside(D,d,law); C["law",law.kind,"level both ways" if abs(law.power)<1e-9 and law.kind=="power" else ""]+=1
    if m is None: bad.append((s,"no member",law)); continue
    signal.alarm(12)
    try: e=ll(0,m)
    except Late: C['my integral cut off']+=1; continue
    finally: signal.alarm(0)
    dif=abs(e-law.log_likelihood); mx=max(mx,dif)
    if dif>1e-4: bad.append((s,law,m.tolist(),e))
print(C,"greatest difference %.1e"%mx,"bad",len(bad)); [print(b) for b in bad[:8]]
