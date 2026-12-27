import sys; sys.argv=["x","none"]; exec(open("./j1b.py").read().split("t0=time.time()")[0])
for nm in("WeibullJointPH","WeibullJointAFT"):
    k,K,M,e,Z=items(6,n=36); cmp(nm+" modes joint",getattr(sp,nm),k,K,markers=M,e=e)
    k,K,M,e,Z=items(2,late=True); cmp(nm+" late entry joint",getattr(sp,nm),k,K,markers=M)
    k,K,M,e,Z=items(3,w=True); cmp(nm+" counts joint",getattr(sp,nm),k,K,markers=M)
