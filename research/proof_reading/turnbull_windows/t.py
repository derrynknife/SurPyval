import pickle,time,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.nonparametric import _window_ceiling as W, _npmle_proof as P
D=pickle.load(open("data.pkl","rb")); o=W.window_ceiling
def w(rows,p,most=1500):
    f=o(rows,p,most); print("   block K",rows.K,"rows",len(rows.n),"windows",len(W.Windows(rows).N),"boxes",f.boxes); return f
W.window_ceiling=w
for i in (223,207,216): 
    d=D[0][i][1]; m=sp.Turnbull.fit(**d,turnbull_estimator="Kaplan-Meier"); a,b=time.process_time(),time.time(); c=m.maximum_check(); print(i,c.status,"cpu",round(time.process_time()-a,1),"wall",round(time.time()-b,1),flush=True)
