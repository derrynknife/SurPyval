"""maximum_check() of the samples of claims.py that have a best answer, at another version: which proofs are lost. ``again.py PART OF``"""
import glob; from claims import *
R=[json.loads(l) for f in sorted(glob.glob("o.*")) for l in open(f)]; R=sorted((o for o in R if "ll" in o),key=lambda o:(o["s"],o["pair"])); a,b=map(int,sys.argv[1:3])
for o in R[a::b]:
    r,lo,hi,c=sample(o["s"]); cc=np.where(c<0,1,np.where(lo<hi,2,0)); e=np.array(["ab"[i] if i>=0 else None for i in c],object)
    m=sp.ParametricCompetingRisks.fit(np.c_[lo,hi],e,c=cc,dist={k:getattr(sp,p) for k,p in zip("ab",o["pair"].split("/"))}); t=time.time(); q=m.maximum_check()
    print(json.dumps(dict(s=o["s"],pair=o["pair"],old=o["check"],oldgap=o["gap"],new=q.status,gap=q.gap,why=q.why,dll=-float(m.neg_ll())-o["ll"],t=round(time.time()-t,1))),flush=True)
