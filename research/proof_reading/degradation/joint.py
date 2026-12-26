import warnings,numpy as np,surpyval as sp,time
def go(l,**a):
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:m=sp.WeibullJointPH.fit(**a);print(" ",l,"|",m.maximum,round(float(m.neg_ll()),6),"W:",[str(x.message)[:90] for x in w][:3],round(time.time()-t,1))
        except Exception as e:print(" ",l,"|",type(e).__name__,str(e)[:150],round(time.time()-t,1))
r=np.random.default_rng(3);n=14;a=np.round(r.normal(1,.5,n),2);b=np.round(r.normal(.5,.15,n),2);x=np.round(np.minimum(8*r.weibull(1.8,n)*np.exp(-.5*a)+1.6,6),2);c=(x==6).astype(int)
line=[{t:float(np.round(a[i]+b[i]*t,4)) for t in np.arange(0,x[i],.5)} for i in range(n)]
noisy=[{t:v+float(np.round(r.normal(0,.2),3)) for t,v in m.items()} for m in line]
go("ordinary",x=x,c=c,markers=noisy)
go("exact lines",x=x,c=c,markers=line)
go("constant within item",x=x,c=c,markers=[{t:float(a[i]) for t in m} for i,m in enumerate(line)])
go("whole-number readings, constant for most",x=x,c=c,markers=[{t:float(round(v)) for t,v in m.items()} for m in line])
go("one item off its line",x=x,c=c,markers=[noisy[0]]+line[1:])
go("two readings each",x=x,c=c,markers=[dict(list(m.items())[:2]) for m in noisy])
go("one reading each",x=x,c=c,markers=[dict(list(m.items())[:1]) for m in noisy])
