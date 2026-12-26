import sys,time
exec(open('tail2.py').read().split("nm=sys.argv")[0])
nm,mode=sys.argv[1],sys.argv[2]; T=time.time(); s=0; tot=lost=iv=0; ex=[]; exl=[]
while time.time()-T<55:
    rng=np.random.default_rng([999,s]); s+=1
    top=np.exp(rng.uniform(np.log(1000),np.log(20000))); n=10; m=int(rng.integers(1,4))
    if mode=='plain': top=np.exp(rng.uniform(np.log(30),np.log(3000))); n=int(rng.choice([20,60])); m=1
    b=float(np.round(rng.uniform(4.5,8),1)); 
    x=np.maximum(1,np.ceil(top*rng.weibull(b,n))).astype(int); x=np.append(x,np.maximum(1,(top*10**rng.uniform(-2.6,-1.2 if mode!='plain' else -.6,m)).astype(int)))
    opt={} if mode=='plain' else {'fixed':{'beta':b}}
    try: D=sp.Discretize(getattr(sp,nm)).fit(x,**opt); I=getattr(sp,nm).fit(np.column_stack([x-1,x]).astype(float),c=np.full(len(x),2),**opt)
    except Exception: continue
    tot+=1; iv+=I.maximum=='verified'
    if I.maximum=='verified' and D.maximum!='verified':
        lost+=1
        if len(exl)<40: exl.append((float(true(nm,I.params,x)-true(nm,D.params,x)),D.maximum,sorted(x.tolist())[:2],int(np.median(x)),len(x),D.params.tolist(),I.params.tolist()))
    if D.maximum=='verified' and mode!='plain':
        sh=float(true(nm,I.params,x)-true(nm,D.params,x))
        if sh>1e-6: ex.append((sh,D.maximum_gap,x.tolist(),opt,D.params.tolist(),I.params.tolist()))
print(nm,mode,'fits',tot,'interval verified',iv,'of these Discretize not',lost,'| falsely verified',len(ex))
for e in sorted(ex,key=lambda q:-q[0])[:3]: print('   ',e)
for e in sorted(exl,key=lambda q:-q[0])[:3]: print('   lost',e)
