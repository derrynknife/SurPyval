import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.multistate import ParametricMultiState as M, ParametricMultiStateRegression as MR, TransitionMatrix as TM
inf=np.inf
def go(t,f,a,b):
    r=[]
    for d in(a,b):
        try: m=f(**d); r.append((np.ravel(m.neg_ll() if callable(m.neg_ll) else m.neg_ll)[0],np.ravel(m.params),float(m.bic())))
        except Exception as e: r.append(repr(e)[:330])
    if any(isinstance(q,str) for q in r): print("REFUSED",t,"same" if r[0]==r[1] else "DIFFERENT",[q if isinstance(q,str) else "FITS" for q in r]); return
    print("same" if np.allclose(r[0][1],r[1][1],rtol=1e-6) and abs(r[0][0]-r[1][0])<1e-8 and abs(r[0][2]-r[1][2])<1e-8 else "DIFFERS",t,r[0][0],r[1][0],r[0][2],r[1][2])
g=np.random.default_rng(5); n=60
# well -> ill -> dead, well -> dead; some units ill when last seen and dead by tr
rows=[]; 
for u in range(n):
    a=round(6*g.weibull(1.5)+.2,2); d=round(9*g.weibull(1.5)+.2,2)
    if d<a: rows.append((u,0.,d,"well","dead",0,0,inf if u%4 else d+2))
    else:
        b=round(a+4*g.weibull(1.3)+.1,2); rows.append((u,0.,a,"well","ill",0,0,None))
        if u%3==0: rows.append((u,a,round(a+.6*(b-a),2),"ill",None,1,b,round(b+1.5,2)))
        else: rows.append((u,a,b,"ill","dead",0,0,inf if u%5 else b+3))
tr={}; 
for r in rows:
    if r[7] is not None: tr[r[0]]=r[7]
tm=TM([("well","ill"),("ill","dead"),("well","dead")])
def data(iv):
    x=np.array([[r[2],r[2]] for r in rows]); to=np.array([r[4] for r in rows],object)
    if iv:
        for k,r in enumerate(rows):
            if r[5]: x[k]=[r[2],tr[r[0]]]; to[k]="dead"
    else: x=x[:,0]
    return dict(x=x,e=to,s=np.array([r[3] for r in rows],object),i=[r[0] for r in rows],tl=[r[1] for r in rows],tr=[tr[r[0]] for r in rows],transitions=tm)
import inspect; print(list(inspect.signature(M.fit).parameters)[:14])
def f(**d): x,e,s=d.pop("x"),d.pop("e"),d.pop("s"); return M.fit(x,e,s,**d)
go("illness-death, ill when last seen",f,data(0),data(1))
z=g.normal(size=(n,1)); Zr=np.array([z[r[0]] for r in rows])
def h(**d): x,e,s=d.pop("x"),d.pop("e"),d.pop("s"); return MR.fit(x,Zr,e,s,**d)
go("the same with a covariate",h,data(0),data(1))
for dist in(sp.Exponential,sp.LogNormal): go("the same "+dist.name,lambda **d:f(dist=dist,**d),data(0),data(1))
# reached given and another end state: on -> failed, on -> scrapped
R=TM([("on","failed"),("on","scrapped")]); x=np.round(8*g.weibull(1.7,40)+.5,2); e=np.array(["failed" if k%3 else None for k in range(40)],object); T=np.round(x+3,2)
xi=np.column_stack([x,np.where(e==None,T,x)]); ei=np.where(e==None,"failed",e)
go("two ends, reached",f,dict(x=x,e=e,s=["on"]*40,i=np.arange(40),tr=T,reached="failed",transitions=R),dict(x=xi,e=ei,s=["on"]*40,i=np.arange(40),tr=T,reached="failed",transitions=R))
go("clock reset",lambda **d:f(clock="reset",**d),dict(x=x,e=e,s=["on"]*40,i=np.arange(40),tr=T,reached="failed",transitions=R),dict(x=xi,e=ei,s=["on"]*40,i=np.arange(40),tr=T,reached="failed",transitions=R))
# with repair (a way back): refused
B=TM([("on","down"),("down","on"),("on","scrapped")])
go("a way back",f,dict(x=[3.,4,6.],e=["down","on",None],s=["on","down","on"],i=[1,1,1],tl=[0,3,4],tr=[9.]*3,reached="scrapped",transitions=B),dict(x=[[3.,3],[4,4],[6.,9]],e=["down","on","scrapped"],s=["on","down","on"],i=[1,1,1],tl=[0,3,4],tr=[9.]*3,reached="scrapped",transitions=B))
# plain fits unchanged by xl: no running unit
