import pickle,time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.nonparametric import _window_ceiling as W
D=pickle.load(open("data.pkl","rb"))[0]; o=W.Windows.__init__; P=[]
def init(s,r): o(s,r); P.append(s)
W.Windows.__init__=init
oh=W.heapq.heappush; r=W.window_ceiling
c0=W.Windows.ceiling
def cl(s,l,u,p,f):
    v=c0(s,l,u,p,f); s.last=(l,u,v[0]-f); s.hist=getattr(s,"hist",[]); s.hist.append((l,u,v[0]-f)); return v
W.Windows.ceiling=cl
for i in (258,273,281,407,419,216):
    P.clear(); m=sp.Turnbull.fit(**D[i][1],turnbull_estimator="Kaplan-Meier"); c=m.maximum_check()
    for p in P:
        if hasattr(p,"hist"):
            small=[h for h in p.hist if np.any(h[1]<1e-12)]
            op=[h for h in p.hist[-2:]]
            print(i,c.status,"K",p.K,"m",len(p.n),"d",len(p.N),"work share",round(p.work/p.most_work,3),"boxes",len(p.hist),"smallest u",min(h[1].min() for h in p.hist),"last over",[float(h[2]) for h in op],"low",p.hist[0][0], "about",W._about(p,p.settled(p.climb(np.ones(p.K),20000)),p.value(p.settled(p.climb(np.ones(p.K),20000)))).rise)
