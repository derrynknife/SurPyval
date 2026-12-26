"""maximum_check() of the slowest samples, alone on the machine."""
import glob; from claims import *
R=sorted((json.loads(l) for f in glob.glob("o.*") for l in open(f)),key=lambda o:-o.get("t",0))[:7]
for o in R:
    r,lo,hi,c=sample(o["s"]); cc=np.where(c<0,1,np.where(lo<hi,2,0)); e=np.array(["ab"[i] if i>=0 else None for i in c],object)
    t=time.time(); m=sp.ParametricCompetingRisks.fit(np.c_[lo,hi],e,c=cc,dist={k:getattr(sp,p) for k,p in zip("ab",o["pair"].split("/"))}); u=time.time(); q=m.maximum_check(); print(o["s"],o["pair"],len(c),"units; fit",round(u-t,1),"check",round(time.time()-u,1),q.status,flush=True)
