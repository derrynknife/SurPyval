import sys,time,numpy as np; np.seterr(all="ignore"); import ceilings as M; from mixcert import sample; from mixcert_run5 import known
seed=int(sys.argv[1]); want=set(map(int,sys.argv[2].split(","))); rng=np.random.default_rng(seed); ns=[15,25,40,60,100]; j=i=0
while want:
    x=sample(rng,ns[j%5]); j+=1; K=known(x)
    if not K: continue
    if i in want: r=M.prove(x,K[0][1],22.,eps=-.001); want.discard(i); print(seed,i,len(x),"new method settled",r[0],"time",round(r[4],1),"peaks",sum(p[1] for p in M.prove.points),"left",r[5],flush=True)
    i+=1
