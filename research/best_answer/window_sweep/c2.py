from sweep import *
import surpyval as sp,pandas as pd
warnings.simplefilter("ignore"); pd.set_option("display.width",220,"display.max_columns",30)
inf=np.inf
A,B,Z=rows("R",n=40)
for nm,f in(("Weibull",lambda d:sp.Weibull.fit(**d)),("WeibullPH",lambda d:sp.WeibullPH.fit(d["x"],Z=Z[:,:1],**{k:v for k,v in d.items() if k!="x"})),("RP",lambda d:sp.RoystonParmar.fit(**d)),("Mix",lambda d:sp.MixtureModel.fit(**d,dist=sp.Exponential,m=2)),("Dist",lambda d:sp.WeibullDistributional.fit(d["x"],Z=Z[:,:1],**{k:v for k,v in d.items() if k!="x"})),("PO spline",lambda d:sp.RoystonParmarPO.fit(d["x"],Z=Z[:,:1],**{k:v for k,v in d.items() if k!="x"}))):
    a,b=f(A),f(B); print(nm,[(round(float(m.neg_ll()),4),round(m.aic(),4),round(m.aic_c(),4),round(m.bic(),4),getattr(m,"effective_n",None) if not callable(getattr(m,"effective_n",None)) else m.effective_n()) for m in(a,b)])
A,B,Z=rows("L",n=40)
f=lambda d:sp.WeibullPH.fit(d["x"],Z=Z[:,:1],**{k:v for k,v in d.items() if k!="x"})
for d in(A,B): print(f(d).diagnose(n_boot=100,random_state=1).table.to_string()[:1800])
for d in(A,B): print("boot 1500",np.round(sp.Weibull.fit(**d).cb([4.,8],method="bootstrap",n_boot=1500,random_state=1),4).tolist())
