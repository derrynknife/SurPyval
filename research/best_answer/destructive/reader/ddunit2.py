"""The spread over four units, in height, median life and 10% life"""
import sys,warnings; sys.path.insert(0,"../wt"); from dd import *; warnings.simplefilter("ignore"); R=[]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    x,y,c,th,tr,d,u=data(s)
    if d in("Normal","LogNormal"): continue
    y=np.maximum(y/u,1e-3); H=[]
    for v in (1.,1e-6,1e3,1e8):
        try:
            m=DD.fit(x,y*v,30.*v,c=c,distribution=DS[d],transform=tr); a=TR[tr](x); e=np.array([a.min(),a.max()]); H.append((m.maximum,-float(m.neg_ll())+np.sum(c==0)*np.log(v),(m.beta[0]+m.beta[1]*e)/(1 if d=="Gamma" else v)))
        except Exception as e: H.append((type(e).__name__,0.,np.ones(2)))
    L=np.array([h[2] for h in H]); R.append((np.ptp([h[1] for h in H]),float(np.max(np.ptp(L,0)/np.max(np.abs(L),0))),len({h[0] for h in H}),s,d,[h[0] for h in H]))
print(len(R),"heights over 1e-6:",[r for r in R if r[0]>1e-6]); print("labels differ:",[r for r in R if r[2]>1]); print("path at the ends over 1e-3 apart:",[r[:2]+r[3:] for r in R if r[1]>1e-3]); 
G=[r for r in R if r[0]<=1e-6 and "no finite maximum" not in r[5]]; print("others: worst height %.1e, worst path %.1e"%(max(r[0] for r in G),max(r[1] for r in G)))
