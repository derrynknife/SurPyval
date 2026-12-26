import time,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); x=np.round(np.random.default_rng(1).weibull(2,30)*10+.1,2); from surpyval.recurrent import HPP,CrowAMSAA
F={"Exponential":lambda:sp.Exponential.fit(x),"Normal":lambda:sp.Normal.fit(x),"Weibull":lambda:sp.Weibull.fit(x),"Weibull c":lambda:sp.Weibull.fit(x,c=(x>12).astype(int)),"HPP":lambda:HPP.fit(np.cumsum(x)),"Crow":lambda:CrowAMSAA.fit(np.cumsum(x)),"boot":lambda:sp.Weibull.fit(x).cb([5.],on="sf",method="bootstrap",n_boot=200)}
for k,f in F.items():
    f(); n=3 if k=="boot" else 60; print(k,"%.3f ms"%(1e3*min((lambda t:([f() for _ in range(n)],time.perf_counter()-t)[1])(time.perf_counter()) for _ in range(5))/n))
