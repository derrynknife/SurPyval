import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
for s,G,per in((3,4,15000),(9,4,15000),(5,2,30000)):
    r=np.random.default_rng([9004,s]); x=10+r.exponential(1,G*per)/.1; g=np.repeat(np.arange(G),per)
    print(s,[ (lambda m:(m.maximum,float("%.3g"%m.theta)))(sp.ExponentialFrailty.fit(x,groups=g,tl=10.)) for _ in range(5)])
