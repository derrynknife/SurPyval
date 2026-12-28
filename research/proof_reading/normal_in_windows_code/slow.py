import numpy as np,time,surpyval as sp,warnings; warnings.simplefilter("ignore")
r=np.random.default_rng(8)
for m in(300,3000,30000):
    x=r.beta(.8,.8,m)*10; tl=-r.random(m)*.1; tr=10+r.random(m)*.1
    t=[]
    for _ in range(3): a=time.perf_counter(); M=sp.Normal.fit(x,tl=tl,tr=tr); t.append(time.perf_counter()-a)
    print(m,round(min(t),2),"s",M.maximum,end=" | ")
print()
