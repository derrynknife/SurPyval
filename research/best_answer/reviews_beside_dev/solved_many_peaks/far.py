import warnings,surpyval as sp,numpy as np; warnings.simplefilter("ignore")
def S(D,**k):
    o=[]
    for q in(dict(solve=True),{}):
        try: m=D.fit(**k,**q); o.append((m.params.tolist(),m.maximum,m.optimizer,float(-m.neg_ll())))
        except Exception as e: o.append(type(e).__name__+": "+str(e)[:110])
    return o
for tr in(1e6,1e9,1e11,1e12,1e14,1e17,1e300): print("Gumbel tr",tr,S(sp.Gumbel,x=[3,4,5.],tr=tr))
for tr in(1e6,1e12,1e100,1e300): print("Weibull tr",tr,S(sp.Weibull,x=[3,4,5.],tr=tr)); 
print("Weibull tl tiny",S(sp.Weibull,x=[3,4,5.],tl=1e-300,tr=20)); print("near ages",S(sp.Weibull,x=[3,3+1e-12,5.],c=[0,-1,0],tr=20)); print("years",S(sp.Gumbel,x=[2024.1,2024.3,2024.9,2025.2],c=[0,-1,0,0],tr=2026.)); print("big counts",S(sp.Weibull,x=[3,4,5.],c=[0,-1,0],n=[10**9]*3,tr=20)); print("counts 1e6",S(sp.Weibull,x=[3,4,5.],c=[0,-1,0],n=[10**6]*3,tr=20)); print("tiny w",S(sp.Weibull,x=[3,4,5.],c=[0,-1,0],w=[1e-6,1,1e6],tr=20))
