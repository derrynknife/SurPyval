"""Renewal regressions and joint models whose start is a one-sample fit, coefficient running off in half of them; to the bit beside another version."""
import numpy as np,surpyval as sp,warnings,json,sys
from surpyval.recurrent import ProportionalIntensityRenewal as A,ProportionalIntensityARA as B,ProportionalIntensityG1Renewal as G
out=open(sys.argv[1],"w")
def go(key,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f(); v=m.neg_ll; v=v() if callable(v) else v; p=np.ravel(np.asarray(getattr(m,"params",None) if not isinstance(getattr(m,"params",None),dict) else list(m.params.values()),float)); o=[float(v).hex(),str(m.maximum),[float(q).hex() for q in p]]
        except Exception as e: o=["ERR",type(e).__name__,str(e)[:200]]
    out.write(json.dumps([key,o,[str(q.message)[:200] for q in w]])+"\n"); out.flush()
for s in range(30):
    r=np.random.default_rng([9790,s]); x,i,c,Z=[],[],[],[]
    for k in range(6):
        g=k%2; t=np.cumsum(10*r.weibull(1.5,5)); m=[5,3][s%2] ; t=t[:m]; last=t[-1]+r.uniform(.5,5)
        if s%3==0 and g: t=t[:0]                 # one group never fails
        x+=[*t,last]; i+=[k]*(len(t)+1); c+=[0]*len(t)+[1]; Z+=[float(g)]*(len(t)+1)
    x=np.round(x,2)
    for nm,F in (("ren",A),("ara",B),("g1",G)): go([s,nm],lambda:F.fit(x,Z,i=i,c=c))
    if s<12:
        n=[8,14][s%2]; items=[]
        for k in range(n):
            a,b=r.normal(2,.4),r.normal(.02,.005); life=100*r.weibull(2)*np.exp(-.9*(a-2)); end=min(life,[120.,60.][s//2%2]); ages=np.arange(0,end,15.)
            items.append(sp.ItemLifetime(k,**{"observed" if life<=end else "right_censored":end},markers=dict(zip(ages,a+b*ages+r.normal(0,.2,ages.size)))))
        go([s,"joint"],lambda:sp.WeibullJointPH.fit(sp.SurpyvalData.from_items(items)))
