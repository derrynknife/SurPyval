# search; where the boxes stop at a point, climb from there; a higher peak found so is the new best
import sys,time,numpy as np, breakA as K, runhp as H
S=H.sets()
def close(y,k=8):
    n=np.ones(len(y)); run=np.zeros(len(y),bool); out={}; g=np.diff(y); R=np.random.default_rng(1)
    for i in range(len(g)):
        for _ in range(4):
            v=K.polish(np.array([np.log(2/len(y)),(y[i]+y[i+1])/2+.05*g[i],np.log(2.4/g[i]),R.choice(y),R.uniform(0,2)]),y,n,run)
            if v and np.exp(max(v[1][2],v[1][4]))*g.min()<3.7: out[round(-v[0],5)]=v[1]
    return out
for nm in (sys.argv[3:] if __name__=="__main__" else []):
    y=np.unique(np.log(np.round(S[nm],2))); n=np.ones(len(y)); run=np.zeros(len(y),bool); P=dict(H.peaks(y)); r0=max(P); P.update(close(y)); t0=time.time(); log=[round(r0,3),round(max(P),3)]
    while True:
        V=max(P); s,t,o,d=H.prove(y,V+float(sys.argv[1]),float(sys.argv[2]))
        if s>0: break
        st=o[5:10]; w=min(max(st[4],1e-6),1-1e-6); v=K.polish(np.array([np.log(w/(1-w)),st[1],st[0],st[3],st[2]]),y,n,run)
        if v and -v[0]>V+1e-6 and np.exp(max(v[1][2],v[1][4]))*np.diff(y).min()<3.7: P[-v[0]]=v[1]; log.append(round(-v[0],3)); continue
        break
    p=P[max(P)]; print(nm,"N",len(y),"best: random starts, close pairs, then",log,"shapes",np.round(np.exp(p[[2,4]]),2),"weight",round(1/(1+np.exp(-p[0])),3),"DONE" if s>0 else "NOT","boxes",abs(s),t,"s",o[:5].astype(int),flush=True)
