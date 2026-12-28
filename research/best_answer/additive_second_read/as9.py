# after the trial: labels that changed; for each new "no finite maximum", is there a better finite answer?
import pickle,glob,collections,warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore")
def L(d): 
    o={}
    for f in glob.glob(f"../as8_{d}[01].pkl"): o.update(pickle.load(open(f,"rb")))
    return o
A,B=L("as"),L("asb"); K=[k for k in A if k in B]; print(len(K),"fits")
print("raised",sum(A[k][0][0] is None for k in K),sum(B[k][0][0] is None for k in K))
ch=[k for k in K if A[k][0][1]!=B[k][0][1]]; print("labels",collections.Counter((B[k][0][1],"->",A[k][0][1]) for k in ch))
print("all labels",collections.Counter(A[k][0][1] for k in K))
est=[k for k in K if A[k][0][0] is not None and B[k][0][0] is not None and A[k][0][2]!=B[k][0][2]]; print("estimate moved",len(est),[(k,A[k][0][0]-B[k][0][0],A[k][0][1],B[k][0][1]) for k in est][:12])
print("warnings",collections.Counter((len(B[k][1]),"->",len(A[k][1])) for k in ch),"others that changed",sum(A[k][1]!=B[k][1] for k in K if k not in ch))
for k in ch[:3]: print(k,"\n  was",B[k][1],"\n  now",A[k][1])
def data(s):
    r=np.random.default_rng([112,s]); n=int(r.choice([4,6,8,12,20,40])); q=int(r.integers(1,3)); Z=r.integers(0,2,(n,q)).astype(float)
    if s%5==0: Z=np.round(r.uniform(0,2,(n,q)),2)
    lim=10**r.uniform(0,2); u=r.random(n)**(1/r.choice([.8,1.,2.,4.])); tr=lim*(np.ones(n) if s%2 else r.uniform(.5,1.5,n)); x=np.round(tr*u*.98+.01*lim,4)
    d=dict(tr=tr)
    if s%3==0: d["tl"]=x*r.uniform(0,.5,n)
    return x,Z,d,lim
def best(k):
    s,nm=k; x,Z,d,lim=data(s); q=Z.shape[1]; b=(np.inf,)
    r=np.random.default_rng([113,s])
    for i in range(24):
        base={"Weibull":[lim*10**r.uniform(-.3,1),10**r.uniform(-.3,1.3)],"Gompertz":[10**r.uniform(-3,1)/lim,10**r.uniform(-1,1.3)/lim],"Rayleigh":[lim*10**r.uniform(-.5,1)],"LogNormal":[np.log(lim)+r.normal(),10**r.uniform(-1,.5)],"Gamma":[10**r.uniform(-.3,1.3),10**r.uniform(-1,1)/lim],"LogLogistic":[lim*10**r.uniform(-.3,1),10**r.uniform(-.3,1.3)]}[nm]
        try: m=sp.AH(getattr(sp,nm)).fit(x,Z=Z,init=base+list(r.uniform(0,.3,q)/lim),**d)
        except Exception: continue
        if m.neg_ll()<b[0]: b=(float(m.neg_ll()),str(m.maximum),np.round(m.params,4).tolist())
    return b
old=[k for k in K if A[k][0][1]==B[k][0][1]=="no finite maximum"]
for tag,ks in(("new",ch),("old",old[:25])):
    n=0;w=0
    for k in ks:
        if A[k][0][1]!="no finite maximum": continue
        n+=1; b=best(k); g=A[k][0][0]-b[0]
        if g>1e-4 and b[1]!="no finite maximum": w+=1; print("  better",tag,k,"n",A[k][3],"by %.3g"%g,b[1:])
    print(tag,"no finite maximum:",n,"with a better finite answer:",w,flush=True)
