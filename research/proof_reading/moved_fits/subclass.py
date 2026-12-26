import warnings,surpyval as sp,numpy as np; warnings.simplefilter("ignore")
class Mine(type(sp.Weibull)): __module__="mine"
M=Mine("Weibull"); x=[4,7,9,12,15,6,8]; Z=[[0.],[1],[0],[1],[0],[1],[1]]
for t,f in (("one sample",lambda:M.fit(x)),("PH",lambda:sp.PH(M).fit(x,Z)),("AFT",lambda:sp.AFT(M).fit(x,Z)),("Distributional",lambda:sp.Distributional(M).fit(x,Z)),("Custom",lambda:sp.CustomDistribution("Weibull",lambda x,a,b:(x/a)**b,["alpha","beta"],((0,None),(0,None)),(0,np.inf)).fit(x))):
    try: m=f(); print(t,m.maximum,m.maximum_gap)
    except Exception as e: print(t,type(e).__name__,str(e)[:80])
