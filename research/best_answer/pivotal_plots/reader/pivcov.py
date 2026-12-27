"""Coverage of the 90% interval of a Weibull's shape and its 10% quantile, by a
simulation written out here: the package gives the fits and bounds, 2,500 samples,
seeds fixed.  Truth: scale 1, shape 1.7.  (pivots depend on the pattern alone.)"""
import warnings,numpy as np,surpyval as sp; from surpyval.univariate.parametric import _pivotal as P
warnings.simplefilter("ignore"); keep={}
def run(name,make,on,h="Nelson-Aalen",rr="y",N=2500):
    r=np.random.default_rng([131]); hit=hq=used=0
    for _ in range(N):
        x,c=make(r)
        if (c==0).sum()<2: continue
        m=sp.Weibull.fit(x,c=c,how="MPP",on_d_is_0=on,heuristic=h,rr=rr); o=np.lexsort((c,x)); f,at=P._units(m); key=(name,on,h,rr,f.tobytes(),at.tobytes())
        if key not in keep: keep[key]=P.pivots(m,1999,7)
        p=keep[key]; b=1/m.params[1]; u=np.log(m.params[0]); lo,hi=np.quantile(p.b,[.05,.95]); W=(p.u-np.log(-np.log(.9)))/p.b; a,z=np.quantile(W,[.05,.95]); q=np.log(-np.log(.9))/1.7
        used+=1; hit+=b/hi<=1/1.7<=b/lo; hq+=u-b*z<=q<=u-b*a
    print("%-34s on=%s %s %s shape %.3f  B10 %.3f  of %d (se .006)"%(name,on,h,rr,hit/used,hq/used,used),flush=True)
n=10; draw=lambda r:np.sort(r.weibull(1.7,n))
def two(k): return lambda r:(lambda x:(np.minimum(x,x[k-1]),(np.arange(n)>=k)*1))(draw(r))
def one(T): return lambda r:(lambda x:(np.minimum(x,T),(x>T)*1))(draw(r))
def late(r): x=draw(r); return np.r_[x[:5],np.full(5,x[4]*1.0001)],(np.arange(n)>=5)*1     # recorded a moment after the fifth failure
def takeaway(r):
    x=draw(r); r.shuffle(x); left=list(np.sort(x)); X=[];C=[]
    for k in range(3):
        t=left.pop(0); X.append(t);C.append(0)
        for _ in range(2): left.pop(int(r.integers(len(left)))); X.append(t);C.append(1)
    X+=left;C+=[0]*len(left); return np.array(X),np.array(C)
for on in (False,True):
    run("type II, 5 of 10",two(5),on); run("type II, 5 of 10",two(5),on,"Blom","x"); run("type I at 0.8",one(.8),on); run("complete",two(10),on)
    run("type II, running a moment later",late,on); run("2 taken away at 3 failures",takeaway,on)
