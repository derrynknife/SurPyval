import json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
for f in ("c2","cs"):
    for i,law,a,b,(x,e,c),na,nb in json.load(open(f+"_diff.json")):
        m=sp.ParametricCompetingRisks.fit(x,e,c=c,dist=getattr(sp,law)); print(f,i,law,m.maximum,round(float(m.neg_ll()),6),{k:[float("%.5g"%z) for z in v.params] for k,v in m.models.items()})
        if i==142: print("   ",x,e,c)
