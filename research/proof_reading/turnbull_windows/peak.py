import pickle,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.nonparametric import _window_ceiling as W
D=pickle.load(open("data.pkl","rb"))[0]; r=W.window_ceiling; S=[]
def w(rows,p,most=None): f=r(rows,p,most); S.append((rows,p,f)); return f
W.window_ceiling=w
for i in (84,95,440,813):
    S.clear(); m=sp.Turnbull.fit(**D[i][1],turnbull_estimator="Kaplan-Meier"); c=m.maximum_check(); print(i,c.by,c.why[:50])
    for rows,p,f in S:
        q=W.Windows(rows); g=p.copy(); out=[]
        for k in range(6):
            out.append(round(q.value(f.p)-q.value(g),9))
            # the EM itself, without the stop on slopes
            for _ in range(50000): 
                g=np.maximum(g/g.sum(),1e-300); D_=q.slopes(g); M=q.units-q.N.sum()+float(np.sum(q.N/(q.V@g))); g=g*(1+D_/M)
            g/=g.sum()
        print("  best less EM from the fit after 0,50k,..250k steps:",out)
        # is it the same peak? likelihood along the line
        a=(p/p.sum()); ts=np.linspace(0,1,201); v=np.array([q.value(a+t*(f.p-a)) for t in ts]); print("  dips on the straight line by",round(float(v[0]-v.min()),7))
