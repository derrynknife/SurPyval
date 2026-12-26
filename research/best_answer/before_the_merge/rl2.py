import surpyval as sp,warnings,copy
from surpyval.utils.maximum_check import MaximumCheck
warnings.simplefilter('ignore')
m=sp.Weibull.fit([4,7,9,12,15,3.3]); 
for v in ('hours',24.):
    try: q=m.rescale_time(v); print('rescaled',q.maximum,q.to_dict().get('maximum'),q.maximum_check().status)
    except Exception as e: print(str(e)[:120])
g=sp.Gamma.fit([4,7,9,12,15],c=[0,0,1,0,1])
for b in (MaximumCheck.beaten([1,2],.3),MaximumCheck.beaten([1,2],.3,'found by a search'),MaximumCheck.beaten({'a':None,'b':[1]},.3,'x')):
    k=copy.deepcopy(g); k._proof=b; print(b); 
    try: print('LOADED',sp.from_json(k.to_json())._proof)
    except Exception as e: print('LOAD',type(e).__name__,str(e)[:300])
