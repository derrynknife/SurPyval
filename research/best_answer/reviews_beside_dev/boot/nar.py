import numpy as np,copy,warnings,surpyval as sp; warnings.simplefilter("ignore")
x=10*np.random.default_rng([9830,1]).weibull(1.6,25); c=copy.copy(sp.Weibull); c.bounds=((0,9.),(0,None))
try: m=c.fit(x); print(m.params,m.maximum)
except Exception as e: print(type(e).__name__,str(e)[:100])
