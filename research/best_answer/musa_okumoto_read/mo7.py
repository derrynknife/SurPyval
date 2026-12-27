import warnings
import numpy as np; from surpyval.recurrent import MusaOkumoto as M
for s in(229,286,357,486,559,834,914):
    r=np.random.default_rng([93,s]); x=[];i=[];c=[]
    for j in range(2):
        m=r.poisson(12); x+=[*np.sort(r.uniform(0,10,m)),10.]; i+=[j]*(m+1); c+=[0]*m+[1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: q=M.fit(x,i=i,c=c); w.clear(); print(s,[np.ravel(q.cif_cb([t],method="lr")).round(4).tolist() for t in(2.,4.)],"warned",len(w))
        except Exception as e: print(s,repr(e)[:80])
