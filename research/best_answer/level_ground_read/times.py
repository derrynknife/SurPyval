import sys; seeds=[int(v) for v in sys.argv[1].split(",")]; w_=sys.argv[2]; sys.argv=["g1.py","0","0","/dev/null","0"]; exec(open("g1.py").read())
for s in seeds:
    k,d=K[s%len(K)]; x,c,w,tl,tr,Z=sample(s); t=time.process_time(); signal.alarm(240)
    try: m=getattr(sp,k)(getattr(sp,d)).fit(x,Z=Z,c=c,n=w,tl=tl,tr=tr); r=(-m.neg_ll(),m.maximum)
    except BaseException as e: r=repr(e)[:50]
    signal.alarm(0); print(w_,s,k,d,round(time.process_time()-t,1),"cpu s",r,flush=True)
