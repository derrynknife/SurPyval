import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters.spacings_proof import best_exists,spacings_of,as_data
from surpyval.univariate.parametric._maximum_exists import read_data
for x,c in (([5.],[0]),([5.,8],[0,0]),([5.,8],[0,1]),([5.,8.,9.],[0,0,0]),([5.,5.],[-1,1])):
    r=spacings_of(x,c,[1]*len(x))
    for n in ("ExpoWeibull","GeneralizedGamma","GeneralizedF","Beta4","Weibull"):
        L=getattr(sp,n,None)
        if L is None: continue
        y=np.array(x)/20 if n=="Beta4" else x
        try:
            rr=spacings_of(y,c,[1]*len(x)); a=read_data(L,as_data(rr),fixed={}); print(x,c,n,best_exists(L,rr)[0],"| level",getattr(a,"level",None),"|",(a.refusal or "")[:150] if a else a)
        except Exception as e: print(x,c,n,type(e).__name__,str(e)[:80])
        try: m=L.fit(y,c=c,how="MPS"); print("     fit:",m.maximum,m.maximum_exists,m.maximum_check().status)
        except Exception as e: print("     fit:",type(e).__name__,str(e)[:90])
