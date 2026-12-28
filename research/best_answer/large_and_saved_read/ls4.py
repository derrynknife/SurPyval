# one nan among several on the same row: said? and per row
import warnings,numpy as np,surpyval as sp
r=np.random.default_rng(109);Z=r.integers(0,2,(40,2)).astype(float);x=5+3*r.gumbel(size=40)
warnings.simplefilter("ignore"); m=sp.GumbelAH.fit(x,Z=Z)
q0=m.qf
for p,rows in(([.3],np.zeros(2)),([.3,.5],np.zeros(2)),([.3,.5],np.zeros((2,2))),([.3,.5],np.array([[0,0],[1.,0]]))):
    m.qf=lambda p,Z: np.where(np.asarray(p)<.4,-np.inf,q0(p,Z))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); o=m.quantile_cb(p,rows)
    print(p,rows.tolist(),np.round(o,2).tolist(),[str(i.message)[:75] for i in w if "nan at" in str(i.message)])
