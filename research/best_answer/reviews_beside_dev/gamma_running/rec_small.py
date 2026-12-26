import numpy as np,json,small_shapes as s, deep as d
from ball import I
def wrap(f,n):
    R=[]
    def g(*b):
        o=f(*b); v,out=(o if isinstance(o,tuple) else (o,np.zeros(o.shape,bool))); i=np.argsort(np.where((v>0)&~out,v,np.inf))[:40]
        R.extend((float(v[k]),*[float(q) for x in b for q in (x.lo[k],x.hi[k])]) for k in i if v[k]>0 and not out[k]); return o
    g.R=R; return g
j1,j3,ps,pf=wrap(s.j1,""),wrap(s.j3,""),wrap(d.psi,""),wrap(d.psi_far,"")
print(s.cover(j1,[(0,2),(.004,1.2)],(40,60)),s.cover(j3,[(0,2),(1.2,8)],(100,80)),d.cover(pf,[(0,12),(0,.1),(0,.83)],(24,4,16)),d.cover(ps,[(0,18),(0,10),(0,.83)],(36,40,16)))
json.dump({k:sorted(f.R)[:300] for k,f in (("j1",j1),("j3",j3),("psi",ps),("far",pf))},open("rec_small.json","w"))
for k,f in (("j1",j1),("j3",j3),("psi",ps),("far",pf)): print(k,*sorted(f.R)[:3],sep="\n   ")
