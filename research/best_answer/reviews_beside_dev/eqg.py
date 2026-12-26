import warnings,numpy as np
from surpyval.recurrent import *
for L in (35.4,28.3,1.1,0.7,12.3,10.):
    x=[L,2*L,3*L]; o=[]
    for n,F in (("K1",lambda:GeneralizedRenewal.fit(x,c=[0,0,1])),("K2",lambda:GeneralizedRenewal.fit(x,c=[0,0,1],kijima="ii")),("ARA",lambda:ARA.fit(x,c=[0,0,1])),("G1",lambda:GeneralizedOneRenewal.fit(x,c=[0,0,1]))):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=F(); o.append(f"{n} {m.maximum} beta={m.params[2]:.2g} ll={m.log_likelihood:.1f}")
            except Exception as e: o.append(n+" refused"+("; stray warnings %d"%len(w) if w else ""))
    print(L,np.diff([0,*x]).tolist(),o)
