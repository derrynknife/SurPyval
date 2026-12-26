# the assumption beside the averages: slopes of the log-normal right to 1e-12 standard errors, for more clusters; by the variance
import sys,re
src=open(sys.argv[1]).read(); src=src.split("while time.time()-t0<25:")[0]+"mp.mp.dps=40"+src.split("mp.mp.dps=40")[1].split("res=collections")[0]
sys.argv=[sys.argv[0],sys.argv[2]]; exec(src)
import time; t0=time.time(); out=collections.defaultdict(float)
while time.time()-t0<55:
    G=int(rng.choice([30,200,600])); h,T,v=data(G,float(rng.choice([1,5,40]))); F=f.LogNormal(h); t=float(rng.choice([.03,.3,1,3,10])); th=np.array([[t]]); b=f.best_points(h,F.value,F.slopes,np.array([[0.,1.]]),th)
    if b is None: continue
    phi,_,g,R=b; q=phi+1e-4*R[0][:,0]; g=F.slopes(h.at(q),th)[0][0]; z=slopemp(f.LogNormal,h,T,v,q[0],t); e=np.array([float(mp.mpf(float(a))-y) for a,y in zip(g,z)]); out[G,t]=max(out[G,t],np.linalg.norm(R[0].T@e))
for k in sorted(out): print(k,"%.1e"%out[k])
