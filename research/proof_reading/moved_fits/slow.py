import time
exec(open(__file__.replace("slow.py","spike.py")).read().split("for a,q,s in")[0])
for a,q,s in (("Weibull",1,68),("Gumbel",2,86),("Normal",2,77),("Logistic",2,77),("Gumbel",2,79),("Normal",2,27)):
    x,Z,c=data(q,s); t0=time.time(); m=Fs[a].fit(x,Z,c=c); t1=time.time(); t=m.maximum_check(); print(a,q,s,"fit %.1f s, maximum_check %.1f s"%(t1-t0,time.time()-t1),t.status,t.why[:90],flush=True)
