import sys,pickle,warnings,time
import numpy as np, surpyval as sp
from gen import make,rows_to_data
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter('ignore')
fam,a,b,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
res=[];T=time.time()
for s in range(a,b):
    d=make(fam,s); r=dict(seed=s)
    try:
        t0=time.time(); data=rows_to_data(sp,d)
        D={'NB':sp.NegativeBinomial,'BG':sp.BetaGeometric,'H':sp.Hypoexponential}.get(fam) or sp.Discretize(getattr(sp,d['fam']))
        m=D.fit(data,**d['opt'])
        r.update(params=np.array(m.params,float),ll=-float(m.neg_ll()),label=m.maximum,gap=m.maximum_gap,p=float(getattr(m,'lfp_p',1) if getattr(m,'lfp',False) else 1),f0=float(getattr(m,'f0',0)))
    except NoFiniteMaximumError as e: r['refused']=str(e)
    except Exception as e: r['error']=type(e).__name__+': '+str(e)[:200]
    r['time']=time.time()-t0; res.append(r)
    if s%5==4: pickle.dump(res,open(out,'wb'))
pickle.dump(res,open(out,'wb')); print(fam,sp.__file__,len(res),time.time()-T)
