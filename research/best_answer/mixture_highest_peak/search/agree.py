"""Many small sets: the boxes' answer beside the best of many climbs, and a height 0.5 too low, which must not go through."""
import sys,time,numpy as np, breakA as K, runhp as H, full as F
from full import close
R=np.random.default_rng(int(sys.argv[1])); t0=time.time(); done=not_done=gained=wrong=low=0; boxes=[]
while time.time()-t0<float(sys.argv[2]):
    N=int(R.integers(5,13)); y=np.unique(np.round(np.r_[R.normal(3,.3,N//2),R.normal(4,.4,N-N//2)],3)); n=np.ones(len(y)); run=np.zeros(len(y),bool)
    P=dict(H.peaks(y,8,int(R.integers(1e6)))); 
    if not P: continue
    first=max(P); ok=False
    for _ in range(20):
        V=max(P); s,t,o,d=H.prove(y,V+.05,3e6)
        if s>0: ok=True; break
        w=min(max(o[9],1e-6),1-1e-6); v=K.polish(np.array([np.log(w/(1-w)),o[6],o[5],o[8],o[7]]),y,n,run)
        if v and -v[0]>V+1e-6 and np.exp(max(v[1][2],v[1][4]))*np.diff(y).min()<3.7: P[-v[0]]=v[1]
        else: break
    V=max(P); gained+=V>first+1e-4
    if not ok: not_done+=1; continue
    done+=1; boxes.append(abs(s)); Q=dict(H.peaks(y,60,1)); Q.update(close(y)); wrong+=bool(Q) and max(Q)>V+.05
    s,_,_,_=H.prove(y,V-.5,2e5); low+=s>0
print("sets done",done,"not done",not_done,"higher peak found by the boxes",gained,"a climb above the answer",wrong,"too low a height went through",low,"boxes, middle and most",int(np.median(boxes)),max(boxes))
