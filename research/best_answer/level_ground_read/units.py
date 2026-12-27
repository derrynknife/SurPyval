# those that the new head moved up: in other units of the age, on the new head
import sys; seeds=[int(v) for v in sys.argv[1].split(",")]; sys.argv=["g1.py","0","0","/dev/null","0"]; exec(open("g1.py").read())
for s in seeds:
    k,d=K[s%len(K)]; x,c,w,tl,tr,Z=sample(s); r=[]
    if d in("Gumbel","Logistic","Normal"): us=(1,24,1/24,1e-3)
    else: us=(1,24,1/24,1e-3)
    ex=(w*(c==0)).sum()
    for u in us:
        signal.alarm(60)
        try: m=getattr(sp,k)(getattr(sp,d)).fit(x*u,Z=Z,c=c,n=w,tl=tl*u,tr=tr*u); r.append(f"{-m.neg_ll()+ex*np.log(u):.6f} {m.maximum}")
        except BaseException as e: r.append(repr(e)[:40])
        signal.alarm(0)
    print(s,k,d,dict(zip(("1","24","1/24","1/1000"),r)),flush=True)
