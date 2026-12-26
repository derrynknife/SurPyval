import re,warnings,numpy as np; warnings.simplefilter("ignore"); src=open("user.py").read(); i=src.index("# the issue's"); j=src.index("for kw in"); import surpyval as sp; exec(src[i:j])
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C,_other_shapes as O
for Y,t in ((Z,"as given"),(Z-Z.mean(0),"centred")):
    R=C.Rows(x,c==0,np.ones(x.size),Y,C.WEIBULL,tl); print(t,[(s,round(O.value(R,s)[0],5)) for s in (.8,.95,1,1.05,1.3,1.6,2,2.4,3)])
