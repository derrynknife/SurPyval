import surpyval as sp,numpy as np
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak,_read,_cover,_at_the_top,_height,_from_chart
np.seterr(all='ignore')
r=[10.181100268212738, 10.13252981008787, 10.103915733391286, 7.400149567253274]; f=[13.802121739075027, 15.968795728158831, 10.570970451902914, 18.253395768442736]
x=r+f+f; c=[1]*4+[0]*4+[1]*4; n=[6]*4+[1]*4+[5]*4
# (18.25 was right censored? keep the drawn data)
c0=[1,1,0,0,1,0,0,1]
D=sp.SurpyvalData(x,c=c,n=n); print('hr=1 with counts',highest_peak(sp.LogLogistic,D))
k=_read(sp.LogLogistic,D,1.); tr,_=_cover(k.rows)
for t in tr:
    if not t.peak: continue
    s,ab=_at_the_top(k.rows,t); gap,a,b=_from_chart(t.chart,s,ab); g=k.first-k.unit*gap; p=k.back(a-b*np.log(k.unit)-k.shift,b)
    print('peak',g,p,-sp.LogLogistic._neg_ll_func(D,*p,g,0.,1.),'given as fit ->',highest_peak(sp.LogLogistic,D,(g,p)).short_by)
    m=sp.LogLogistic.fit(x,c=c,n=n,offset=True,init=[g,*p]); print('  fit from it',m.maximum,m.gamma,-m._neg_ll)
