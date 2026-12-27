import sys; pass
import numpy as np,warnings,time
from samples import *; import surpyval as sp
from surpyval.univariate.parametric.fitters import windowed_proof as wp, _truncated_maximum as tm
import certify, certify_laws
np.seterr(all='ignore'); np.set_printoptions(linewidth=200,precision=6)
kind,lo,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); gen=dict(ordinary=ordinary,odd=odd,small=small)[kind]; T=float(sys.argv[4]); t0=time.time()
import collections; C=collections.Counter()
for k in range(lo,hi):
    if time.time()-t0>T: break
    fam,d=gen(k); dist=getattr(sp,fam)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try: m=dist.fit(d['x'],c=d['c'],n=d['n'],tl=d['tl'],tr=d['tr'])
        except Exception as e: m=None; msg=str(e)[:90]
    cert=(certify if fam in('Normal','LogNormal') else certify_laws).certify(fam,**d,budget=40000)
    word=cert[0].split(':')[0]
    if m is None: C['refused | '+word]+=1; 
    else:
        rows=tm.truncated_rows(dist,m.surv_data)
        if rows is None: continue
        pl,s=tm.place_and_spread(dist,m.params); r=wp.check(fam+'_',rows,pl,s); mine='proven' if r.gap else 'higher' if r.higher else r.why
        C[f'{m.maximum} | {mine} | {word}']+=1
        if word=='highest' and r.gap:
            v=float(cert[1]); w=-m.neg_ll()
            if abs(v-w)>1.1e-6: print('DIFF',kind,k,fam,v,w)
        elif not (word=='none' and mine=='no higher than a limit'): print(kind,k,fam,m.maximum,m.params,mine,cert[0],cert[1],-m.neg_ll(),tm.number_to_beat(rows,tm._FAMILIES[fam+'_'][1]).log_likelihood)
    if m is None and word=='highest': print('REFUSED but highest',kind,k,fam,msg)
for q in C.items(): print(q)
