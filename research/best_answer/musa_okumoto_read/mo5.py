import warnings
import numpy as np, importlib.util, sys
from surpyval.recurrent import MusaOkumoto as M
s=importlib.util.spec_from_file_location("t",sys.argv[1]); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
x,i,c=T._LITTLE_GROWTH; e=np.array(c)==1; X=np.array(x,float)
def nll(a,b):
    G=lambda u: np.log1p(a*b*u)/b if b>0 else a*u
    return G(X[e]).sum()-np.sum(np.log(a)-np.log1p(a*b*X[~e]))
for L in(9.02,9.07,9.4,9.625):
    g=np.r_[0,np.geomspace(1e-6,1,4000)]; v=[nll(np.expm1(b*L)/(b*78000) if b else L/78000,b) for b in g]; k=np.argmin(v); print(L,"best theta",g[k])
warnings.simplefilter("always")
for t in([78000.],[78000.],[20000.],[50000.],[100000.],[150000.],[190000.],[20000.,78000.,150000.]):
    m=M.fit(x,i=i,c=c)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); print(t,np.asarray(m.cif_cb(t,method="lr")).round(5).tolist(),[str(q.message)[:120] for q in w])
