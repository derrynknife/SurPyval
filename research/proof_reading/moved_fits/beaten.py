"""What a 'local maximum' says: the rise in the warning, 'by' and the parameters of maximum_check(), with weights and centred too."""
import warnings,re,numpy as np,surpyval as sp
exec(open(__file__.replace("beaten.py","spike.py")).read().split("for a,q,s in")[0])
bad=n=0
for a,q,s in (("Weibull",1,68),("Weibull",1,77),("LogNormal",2,71),("Weibull",2,27),("Normal",2,27),("Gumbel",2,86),("Normal",2,77),("Logistic",2,77),("Gumbel",2,79)):
    x,Z,c=data(q,s)
    for tag,k in (("",{}),("w=1000",{"w":np.full(len(x),1000.)}),("center",{"center":True})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=Fs[a].fit(x,Z,c=c,**k)
            except TypeError: continue
        said=[re.search(r"higher by ([\d.e+-]+)",str(v.message)) for v in w]; said=[float(v[1]) for v in said if v]
        t=m.maximum_check(); n+=1
        if t.params is None: print(a,q,s,tag,m.maximum,t.status,said,t.why[:80]); continue
        with np.errstate(all="ignore"): there=float(m.model.neg_ll(m.data,*t.params)); here=float(m.model.neg_ll(m.data,*np.nan_to_num(m.params)))
        print(a,q,s,tag,m.maximum,t.status,"warned",said,"by",round(t.by,4),"really",round(here-there,4),"nll",round(m.neg_ll(),3))
m=Fs["Weibull"].fit(*data(1,68)[:2],c=data(1,68)[2]); print(m); print(m.maximum_check())
with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); Fs["Weibull"].fit(*data(1,68)[:2],c=data(1,68)[2]); print(w[0].message)
