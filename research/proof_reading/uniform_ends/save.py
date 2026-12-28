import sys,json,surpyval as sp,warnings,numpy as np; warnings.simplefilter("ignore")
D=[dict(x=[3.,5,9],w=[1,2,1]),dict(x=[3.,5,9],fixed={"a":2.}),dict(x=[3.,5,9,6,12],c=[0,0,0,1,1],lfp=True),dict(x=[3.,5,9,6,12],c=[0,0,0,1,1],lfp=True,w=[1,2,1,1,2]),dict(x=[3.,5,9])]
f=sys.argv[2]
if sys.argv[1]=="w": json.dump([sp.Uniform.fit(**d).to_dict() for d in D],open(f,"w"))
else:
    for d in json.load(open(f)):
        m=sp.from_dict(d); o=[getattr(m,"optimizer","-"),str(m.maximum),m.params.round(5).tolist(),round(float(m.lfp_p),5),round(float(m.neg_ll()),5)]
        for g in(lambda:m.cb([5.],method="lr"),lambda:m.maximum_check().status,lambda:m.rescale_time(2.).params,lambda:m.standard_errors()):
            try: v=g(); o.append(np.round(v,4).tolist() if not isinstance(v,(str,dict)) else v)
            except Exception as e: o.append(type(e).__name__+" "+str(e)[:60])
        print(o)
