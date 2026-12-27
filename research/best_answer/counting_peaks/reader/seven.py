from count_all import *
from surpyval.tests.univariate.parametric.test_every_peak import THREE
m=sp.Weibull.fit(**THREE); print(m.peak_count(), m.params, m.other_peaks)
cu=oc.curve_of(sp.Weibull,m.surv_data); own=Own(cu.opens,cu.start,cu.end,cu.closes,cu.exact,cu.n)
b=np.geomspace(1e-5,400,200000)
z=[]
for i in range(0,len(b),5000):
    z.append(own.best(b[i:i+5000])[1])
s=np.sign(np.concatenate(z)); i=np.flatnonzero(s[:-1]!=s[1:]); print([(float(b[j]/cu.wide),float(s[j])) for j in i])
