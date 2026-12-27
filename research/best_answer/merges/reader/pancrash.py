import sys,warnings,numpy as np,surpyval as sp,traceback; sys.path.insert(0,"../wt"); from pan0 import visits; warnings.simplefilter("ignore")
t,st,i,A=visits(117); Z=np.array([[float(j%2)] for j in i]); print(list(zip(i,t,st)),A)
try: m=sp.PanelMultiStateRegression.fit(x=t,s=st,i=i,Z=Z,transitions=A); print(m.maximum,m.neg_ll())
except Exception: print("\n".join(traceback.format_exc().split("\n")[-9:]))
