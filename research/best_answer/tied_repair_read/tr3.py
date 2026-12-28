import warnings; warnings.simplefilter("ignore")
import sys,numpy as np, surpyval as sp; from surpyval.recurrent import GeneralizedRenewal as GR, ARA; from surpyval.recurrent.renewal.fit_mixin import RenewalFitMixin as F
src=open("tr1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in(")]
for s in(41,29):
    g={"np":np,"s":s}; exec("if 1:\n"+body,g); print(s,"unit %.3g"%g["u"],[(int(a),round(float(b/g["u"]),3),int(c)) for a,b,c in zip(g["i"],g["x"],g["c"])])
    for x in(g["x"],g["x"]/g["u"],(g["x"]/g["u"]).round(3)):
        for nm,f in(("K1",lambda:GR.fit(x,i=g["i"],c=g["c"],kijima="i")),("K1 init",lambda:GR.fit(x,i=g["i"],c=g["c"],kijima="i",init=[.557,3*x.max()/20,1.2])),("ARA",lambda:ARA.fit(x,i=g["i"],c=g["c"]))):
            try: m=f(); print("  ",nm,m.maximum,getattr(m,"q",getattr(m,"rho",None)),m.model.params,-m._neg_ll(np.r_[getattr(m,"q",getattr(m,"rho",None)),m.model.params]))
            except Exception as e: print("  ",nm,type(e).__name__,str(e)[:230])
