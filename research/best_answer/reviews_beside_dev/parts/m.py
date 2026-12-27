"""Competing risks from fitted causes, one by each method."""
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
x=np.array([4,7,9,12,15,8.5,11,20,6.2,14]);c=np.array([0,1]*5)
a=sp.Weibull.fit(x,c=c); 
for how in ("MLE","MPS","MSE","MPP"):
    b=sp.Weibull.fit(x,c=1-c,how=how); m=sp.ParametricCompetingRisks.from_fitted({"a":a,"b":b}); m2=sp.ParametricCompetingRisks.from_fitted({"a":b,"b":b})
    print(how,[k.maximum for k in m.models.values()],m.maximum,m.maximum_gap,"|",m2.maximum,m2.maximum_gap)
