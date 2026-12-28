import sys,warnings; sys.path.insert(0,"../wt"); from dd import *; warnings.simplefilter("ignore"); n=bad=0
for s in range(3000,3260):
    x,y,c,th,tr,d,u=data(s)
    if d in("Normal","LogNormal"): continue
    y=y/u; th=30.; y=np.maximum(y,1e-3); H=[]
    for v in (1.,1e-6,1e3,1e8):
        try: m=DD.fit(x,y*v,th*v,c=c,distribution=DS[d],transform=tr); H.append((m.maximum,-float(m.neg_ll())+np.sum(c==0)*np.log(v)))
        except Exception as e: H.append((type(e).__name__,0.))
    n+=1
    if np.ptp([h[1] for h in H])>1e-5 or len({h[0] for h in H})>1: bad+=1; print(s,d,tr,s%4,[(h[0],round(h[1],6)) for h in H],flush=True)
print(n,"differ",bad)
