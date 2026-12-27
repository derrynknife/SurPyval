"""One at a time: seconds of a fit (least of two); bootstrap; a user's own law; fixed, init, center."""
import sys,time,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data,L
warnings.simplefilter("ignore"); D=dict(L); part=sys.argv[1]
def sec(f,r=2):
    best=9e9
    for _ in range(r): t=time.time(); o=f(); best=min(best,time.time()-t)
    return best,o
if part=="fit":
    for s,n in ((1533,"WPH"),(1713,"WPH"),(1555,"WPH"),(465,"WPH"),(1555,"POLL"),(520,"WAFT"),(425,"WAFT"),(1849,"WAFT"),(31,"LLAFT"),(35,"WPH"),(1760,"ExpPH")):
        k,_=data(s); t,m=sec(lambda:D[n].fit(**k)); print(s,n,len(k["n"]),k["Z"].shape[1],round(t,2),m.maximum,round(-float(m.neg_ll()),6),flush=True)
if part=="boot":
    for s,n in ((35,"WPH"),(151,"POLL"),(1719,"POLL"),(3,"WPH"),(1,"POLL")):
        k,_=data(s); m=D[n].fit(**k)
        try: t,o=sec(lambda:np.round(np.asarray(m.param_cb("coef_0",method="bootstrap",n_boot=40,random_state=1)),3).tolist(),1); print(s,n,m.maximum,"40 refits",round(t,1),"s",o,flush=True)
        except Exception as e: print(s,n,m.maximum,type(e).__name__,str(e)[:140])
if part=="opt":
    class MyW(type(sp.Weibull)): pass
    for s,n in ((35,"WPH"),(176,"WPH"),(1552,"WPH")):
        k,_=data(s)
        for t,o in (("plain",{}),("center",dict(center=True)),("fixed beta",dict(fixed={"beta":2.})),("fixed coef",dict(fixed={"coef_0":.5})),("init",dict(init=[5.,3.]+[0.]*k["Z"].shape[1]))):
            try: m=sp.WeibullPH.fit(**k,**o); print(s,t,m.maximum,round(-float(m.neg_ll()),6),np.round(m.params,3).tolist(),flush=True)
            except Exception as e: print(s,t,type(e).__name__,str(e)[:100])
