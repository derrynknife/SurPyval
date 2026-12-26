import sys,pickle,os,numpy as np,time
from gen import make
from ref import search
fam,a=sys.argv[1],int(sys.argv[2]); H=pickle.load(open(f'out/head_{fam}_{a}.pkl','rb')); B={r['seed']:r for r in pickle.load(open(f'out/base_{fam}_{a}.pkl','rb'))}
out=[];T=time.time()
for r in H:
    d=make(fam,r['seed']); b=B.get(r['seed'],{})
    kw=dict(params=r['params'],p=r['p'],f0=r['f0']) if 'params' in r else {}
    best,nat,at,sc_,v,f=search(fam,d,**kw,starts=8)
    out.append(dict(r,best=best,nat=nat,at=at,scale=sc_,v=v,base=b))
pickle.dump(out,open(f'out/chk_{fam}_{a}.pkl','wb')); print(fam,a,time.time()-T)
