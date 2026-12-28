# (1) a row that says nothing keeps its conditions; (2) small and large units of Z; (3) nearly cancelling covariates
import warnings,numpy as np,surpyval as sp
def f(d,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=getattr(sp,"ExponentialAH") if d=="E" else sp.AH(sp.Rayleigh); m=m.fit(**k); q=m.maximum_check(); return m.params,m.maximum,m.maximum_exists,q.status,q.theorem[-20:],(q.exists_theorem or "")[-4:],[str(i.message)[:70] for i in w]
        except Exception as e: return repr(e)[:150]
print("no silent",f("E",x=[4,7,9],Z=[[0],[0],[1]],c=[0,0,-1]))
print("silent -1",f("E",x=[4,7,9,3],Z=[[0],[0],[1],[-1]],c=[0,0,-1,1],tl=[0,0,0,3]))
for sil in(0,3): print("Rayleigh silent at",sil,f("R",x=[4,7,9,5,sil],Z=[[0],[0],[1],[1],[1]],c=[0,0,0,1,1],tl=[0,0,0,0,sil]))
print("Rayleigh without",f("R",x=[4,7,9,5],Z=[[0],[0],[1],[1]],c=[0,0,0,1]))
x=[3,5,8,9,12,15]
for k in(1,1e-5,1e-7,1e-8,1e-9,1e-12,1e6):
    for tag,Z in(("all above 0",[1,2,1.5,1,3,2]),("a 0 among them",[0,2,1.5,0,3,2])): print(k,tag,*[f(d,x=x,Z=np.array(Z)[:,None]*k) for d in "ER"],sep="\n   ")
