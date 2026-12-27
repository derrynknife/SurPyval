import warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression._fit_skeleton import has_survivors
inf=np.inf
for nm,k in {"c=2 to inf":dict(x=[[1,2],[3,inf]],c=[2,2]),"xl xr to inf":dict(xl=[1,3],xr=[2,inf]),"c=1":dict(x=[1,2],c=[0,1]),"failed":dict(x=[1,2]),"left":dict(x=[1,2],c=[-1,0]),"n 0":dict(x=[1,2],c=[0,1],n=[1,0])}.items():
    try: d=sp.SurpyvalData(**k); print(nm,d.c,getattr(d,"n",None),has_survivors(d))
    except Exception as e: print(nm,type(e).__name__,str(e)[:90])
def go(f,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(**k); return m.maximum,[str(q.message)[:330] for q in w]
        except Exception as e: return type(e).__name__,str(e)[:330]
Z=np.repeat([0.,1.],10)[:,None]; late=dict(x=[11]*9+[1000]+[22]*9+[2000],Z=Z,tl=np.repeat([10.,20.],10))
for f in (sp.PO(sp.LogLogistic),sp.AFT(sp.LogLogistic),sp.WeibullPH,sp.LogNormalAFT): print(type(f).__name__[:14],f.dist.name,go(f,**late))
x=[[1,2],[2,3],[3,4],[5,inf],[6,inf],[7,inf]]; g=np.array([1,1,1,0,0,0.])[:,None]
for f in (sp.PO(sp.LogLogistic),sp.PH(sp.Gompertz),sp.PH(sp.Gamma),sp.AFT(sp.Gamma)): print("ranges to inf",f.dist.name,go(f,x=x,c=[2]*6,Z=g))
from surpyval import AcceleratedLife,life_models as lm
print("AL",go(AcceleratedLife(sp.LogLogistic,lm.GeneralLogLinear),x=late["x"],Z=Z+1,tl=late["tl"]))
