import sys,warnings; sys.path.insert(0,"../wt"); from dd import *
for s,v in ((3208,1.),(3208,1e8),(3168,1e8),(3147,1.)):
    x,y,c,th,tr,d,u=data(s); y=np.maximum(y/u,1e-3)*v
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=DD.fit(x,y,30*v,c=c,distribution=DS[d],transform=tr); own=best(d,TR[tr](x),y,c,s)
    print(s,d,v,len(x),m.maximum,-m.neg_ll(),own,m.beta/v,m.sigma,m.qf([.1,.5]),[str(q.message)[:90] for q in w])
