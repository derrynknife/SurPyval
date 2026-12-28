import sys,time,warnings,numpy as np,surpyval as sp,json; sys.path[:0]=["mp"]; from cases import case; warnings.simplefilter("ignore")
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    law,rows,R=case(i); D=getattr(sp,law); xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows))
    try: m=D.fit(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int))
    except Exception: continue
    t=time.time(); c=m.maximum_check(); print(json.dumps(dict(i=i,mx=m.maximum,st=c.status,gap=getattr(c,"gap",None),by=getattr(c,"by",None),why=str(c.why)[:140],t=round(time.time()-t,2),ll=-float(m.neg_ll())),default=float),flush=True)
