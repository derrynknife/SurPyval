import sys; sys.path.insert(0,".")
from sweep import *
import surpyval as sp, warnings
A,B,Z=rows("R",n=60); e=np.array([None if q==1 else "ab"[j%2] for j,q in enumerate(A["c"])],object)
f=lambda d,**k:sp.CoxPH.fit(d["x"],Z=Z[:,:1],e=e,**{q:v for q,v in d.items() if q!="x"},**k)
z=np.array([[1.]])
for t,d,k in(("coded",A,{}),("coded include",A,dict(masked="include")),("interval include",B,dict(masked="include"))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f(d,**k); print(t,type(m).__name__,"cif a",np.round(np.ravel(m.cif([3.,6.,12.],z,"a")),5),"b",np.round(np.ravel(m.cif([3.,6.,12.],z,"b")),5),"sf",np.round(np.ravel(m.sf([3.,6.,12.],z)),5))

        except Exception as x: print(t,repr(x)[:600])
        for q in w: print("   W",str(q.message)[:300])
one=sp.CoxPH.fit(B["x"],Z=Z[:,:1],**{q:v for q,v in B.items() if q!="x"}); print("one cause, all failures: sf",np.round(np.ravel(one.sf([3.,6.,12.],z)),5))
