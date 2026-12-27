import sys,warnings,traceback,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from pan0 import visits; warnings.simplefilter("ignore")
from surpyval.multistate import ParametricPanelMultiState as PP
t,st,i,A=visits(336); print(list(zip(i,t,st)),A)
try: print(PP.fit(t,st,i=i,transitions=A,dist=sp.Weibull).maximum)
except Exception: print("\n".join(traceback.format_exc().split("\n")[-26:]))
