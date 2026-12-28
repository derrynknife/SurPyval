import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from solver import *
def sample(rng,N):
    kind=rng.integers(4); out=[]
    while len(out)<N:
        y=rng.normal(0,1); tl,tr=-np.inf,np.inf
        if kind in(1,3): tl=rng.choice([-np.inf,-1.2,-.6,0.])
        if kind in(2,3): tr=rng.choice([np.inf,1.5,.9,.4])
        if not tl<y<tr or tl>=tr: continue
        q=rng.random()
        if q<.5: l=r=y
        elif q<.7: l,r=(c:=max(rng.normal(0,1),tl+.05) if np.isfinite(tl) else rng.normal(0,1)),np.inf
        elif q<.85: l,r=-np.inf,y+rng.exponential(.5)
        else: a=rng.exponential(.4); l,r=y-a,y+rng.exponential(.4)
        if q>=.5: l,r=max(l,tl),min(r,tr)
        if l>r or (l==tl and r==tr) or(l==r and q>=.5): continue
        out.append((l,r,tl,tr))
    return kind,np.array(out)
tot={k:[0]*6 for k in range(4)}; looks=[]; tn=ts=0; bad=[]
t0=time.time(); seed=int(sys.argv[1]); 
while time.time()-t0<55:
    rng=np.random.default_rng(seed); N=int(rng.choice([8,20,60,200])); kind,a=sample(rng,N); l,r,tl,tr=a.T*1.
    n=np.ones(N); 
    c=np.where(l==r,0,np.where((r==np.inf)|((r==tr)&(l>tl)&0),1,np.where(l==-np.inf,-1,2)))
    x=np.where(c[:,None]==2,np.c_[l,r],np.where(c[:,None]==-1,np.c_[r,r],np.c_[l,l]))
    s=time.perf_counter()
    try: m=sp.Normal.fit(x,c=c,tl=tl,tr=tr); f=-m.neg_ll(); lab=m.maximum
    except ValueError as e: f=None; lab="refused"
    ts+=time.perf_counter()-s
    d=D(l,r,tl,tr,n); s=time.perf_counter(); y=np.where(np.isfinite(l),np.where(np.isfinite(r),(l+r)/2,l),r); mu,sg,ll,ok=solve(d,y.mean(),max(y.std(),1e-3)); tn+=time.perf_counter()-s
    T=tot[kind]; T[0]+=1
    if f is None: T[1]+=1; T[2]+=ok
    else:
        if ok: looks.append(d.looks)
        if ok and abs(ll-f)<1e-6: T[3]+=1
        elif ll>f+1e-6: T[4]+=1; bad.append((seed,kind,N,lab,f,ll,ok,mu,sg))
        else: T[5]+=1; bad.append((seed,kind,N,lab,f,ll,ok,mu,sg))
    seed+=1
print("kind: fits, refused, (of them trial ended), same, trial higher, trial lower or not ended")
for k,v in tot.items(): print(["no window","late entry","right","both"][k],v)
print("looks: median",np.median(looks),"99%",np.quantile(looks,.99),"most",max(looks)); print("time per sample ms: SurPyval",1e3*ts/sum(v[0] for v in tot.values()),"trial",1e3*tn/sum(v[0] for v in tot.values()))
for b in bad[:14]: print(b)
