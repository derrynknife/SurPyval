exec(open(__file__.replace("why.py","spike.py")).read().split("for a,q,s in")[0])
import re
for a,q,s in (("Weibull",1,68),("Weibull",1,77),("LogNormal",2,71),("Weibull",2,27),("Normal",2,27),("Gumbel",2,86),("Normal",2,77),("Logistic",2,77),("Gumbel",2,79)):
    x,Z,c=data(q,s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=Fs[a].fit(x,Z,c=c)
    t=m.maximum_check(); print(a,q,s,"warned",re.search(r"higher by ([\d.]+)",str(w[0].message))[1],"by",round(t.by,3),"|",t.why)
print(w[0].message)
