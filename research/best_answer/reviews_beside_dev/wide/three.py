import numpy as np,surpyval as sp,warnings,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from ind import data
warnings.simplefilter("ignore"); n=24
def go(fam,s,wn,f):
    x,c,tl,tr,Z=data(fam,s,"running+found",wn); kw=dict(c=c)
    if wn[:4] in("left","both"): kw["tl"]=tl
    if wn[:4] in("righ","both"): kw["tr"]=tr
    try: m=f(getattr(sp,fam),x,Z[:,None],kw); return round(-float(m.neg_ll()),3),str(m.maximum)[:14]
    except Exception as e: return type(e).__name__,str(e)[:40]
print(go("LogNormal",0,"left one",lambda D,x,Z,k:sp.MixtureCure(D).fit(x,Z,**k)),go("Gamma",1,"left one",lambda D,x,Z,k:sp.MixtureCure(D).fit(x,Z,**k)),go("LogLogistic",0,"left own",lambda D,x,Z,k:sp.MixtureCure(D).fit(x,Z,**k)),"| lfp",go("Gompertz",1,"left some",lambda D,x,Z,k:D.fit(x,lfp=True,**k)),go("Gompertz",0,"none",lambda D,x,Z,k:D.fit(x,lfp=True,**k)),"| NB",go("NegativeBinomial",0,"both some",lambda D,x,Z,k:sp.PH(D).fit(x,Z=Z,**k)))
