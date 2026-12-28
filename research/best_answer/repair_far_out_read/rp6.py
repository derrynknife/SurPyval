import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp; from surpyval.recurrent import GeneralizedRenewal as GR
src=open("rp1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in L:")]
for s,k in((39,"ii"),(42,"i"),(42,"ii"),(78,"ii"),(1013,"i"),(1025,"i")):
    g={"np":np,"s":s}; exec("if 1:\n"+body,g); m=GR.fit(g["x"],i=g["i"],c=g["c"],dist=sp.Exponential,kijima=k); print(s,k,m.maximum)
