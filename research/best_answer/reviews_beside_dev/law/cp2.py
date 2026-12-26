import copy,numpy as np,warnings; warnings.simplefilter("ignore")
from surpyval.recurrent import *
print("copy is the same object:",copy.copy(CrowAMSAA) is CrowAMSAA, type(CrowAMSAA).__mro__[1:4], [n for n in dir(CrowAMSAA) if n in("cif","iif","log_iif","rocof")])
r=np.random.default_rng(3); x=np.sort(np.round(100*r.random(24)**.8,2)); X=np.r_[x,101.]; c=[0]*24+[1]
def show(n,f):
    try: m=f(); print("%-34s"%n,np.round(m.params,4),m.maximum,"exists",getattr(m,"maximum_exists","-"),"cif(50) %.4f"%np.ravel(m.cif([50.]))[0],"ll %.5f"%-m.neg_ll())
    except Exception as e: print(n,"REF",str(e)[:120])
show("Crow",lambda:CrowAMSAA.fit(X,c=c))
fs={n:(lambda f:lambda s,x,a,b:f(x,2*a,b))(getattr(CrowAMSAA,n)) for n in ("cif","iif","log_iif")}
C=type("Crow",(type(CrowAMSAA),),{"__module__":"users",**fs})(); show("changed class",lambda:C.fit(X,c=c))
H=type("Lin",(type(CrowAMSAA),),{"__module__":"users","cif":lambda s,x,a,b:CrowAMSAA.cif(x,a,b)+.05*x,"iif":lambda s,x,a,b:CrowAMSAA.iif(x,a,b)+.05,"log_iif":lambda s,x,a,b:np.log(1)+__import__("autograd.numpy",fromlist=["x"]).log(CrowAMSAA.iif(x,a,b)+.05)})()
show("changed class, + .05",lambda:H.fit(X,c=c))
for n,b in (("Crow",CrowAMSAA),("scaled",C),("+.05",H)):
    show("ChangePoint of "+n,lambda:ChangePoint(b).fit(X,c=c)); show("ChangePoint 40 of "+n,lambda:ChangePoint(b,40.).fit(X,c=c))
