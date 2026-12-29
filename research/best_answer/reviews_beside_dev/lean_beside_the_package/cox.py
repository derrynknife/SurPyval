"""CoxRows/CoxSamples/CoxSubcohort in numbers beside the package: sampling weights, CoxAalen in groups, borgan-i and -ii: cox.py"""
import numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp; from collections import Counter
cnt=Counter(); worst=Counter()
def slope(terms,b,Z):  # terms: (D idx, wD, [(c,idx,a)])
    g=np.zeros(Z.shape[1]); size=1e-300
    for D,wd,logs in terms:
        g+=wd@Z[D]
        for c,R,a in logs: e=a*np.exp(Z[R]@b); g-=c*(e@Z[R])/e.sum(); size+=c
    return np.max(np.abs(g))/size
def lik(terms,b,Z): return sum(wd@(Z[D]@b)-sum(c*np.log((a*np.exp(Z[R]@b)).sum()) for c,R,a in logs) for D,wd,logs in terms)
def rows(x,c,tl,s,w,ties,used=None):
    out=[]
    for g in np.unique(s):
        for t in np.unique(x[(c==0)&(s==g)]):
            R=np.flatnonzero((s==g)&(tl<t)&(x>=t)); D=np.flatnonzero((s==g)&(x==t)&(c==0)); m=len(D); W=w[D].sum()
            out.append((D,w[D],[(W,R,w[R])] if ties=='breslow' else [(W/m,R,np.where(np.isin(R,D),1-k/m,1)*w[R]) for k in range(m)]))
    return out
for q in range(240):
    r=np.random.default_rng([291232,q]); N=int(r.integers(12,40)); p=int(r.integers(1,3)); Z=np.round(r.normal(size=(N,p)),2); x=np.ceil(r.exponential(5,N)*(1 if q%2 else 10)); c=(r.uniform(size=N)<.3).astype(int); tl=np.where(r.uniform(size=N)<.3,np.floor(x*r.uniform(0,.9,N)),0.); w=np.exp(r.normal(0,1,N)); ties=('breslow','efron')[q//2%2]
    try:
        M=sp.CoxPH.fit(x,Z,c=c,tl=tl,w=w,tie_method=ties); b=np.asarray(M.beta if hasattr(M,'beta') else M.params,float); T=rows(x,c,tl,np.zeros(N),w,ties); worst['weights, slope']=max(worst['weights, slope'],slope(T,b,Z)); cnt['weights']+=1
        G=getattr(M,'maximum_gap',None)
        if G is not None:
            L=lik(T,b,Z); worst['above the gap']=max(worst['above the gap'],max(lik(T,b+r.normal(size=p)*10**r.uniform(-4,0),Z)-L-G for _ in range(30))); cnt['gaps']+=1
    except Exception as e: cnt['weights '+type(e).__name__]+=1
    grp=r.integers(0,2,N).astype(float)
    try:
        M=sp.CoxAalen.fit(x,np.c_[grp,Z],c=c,tl=tl,additive=[0]); b=np.asarray(M.beta,float); b=b[-p:] if len(b)>p else b; last=getattr(M,'tau',None)
        T=rows(x,c,tl,grp,np.ones(N),'breslow'); worst['CoxAalen, all failures']=max(worst['CoxAalen, all failures'],0); s0=slope(T,b,Z)
        # the failures up to some last age
        best=min([s0]+[slope(rows(x,np.where(x>t,1,c),tl,grp,np.ones(N),'breslow'),b,Z) for t in np.unique(x[c==0])]); worst['CoxAalen, slope']=max(worst['CoxAalen, slope'],best); cnt['CoxAalen']+=1
    except Exception as e: cnt['CoxAalen '+type(e).__name__+str(e)[:40]]+=1
    # borgan
    NN=60; z=np.round(r.normal(size=(NN,p)),2); st=r.integers(0,2,NN); X=np.ceil(r.exponential(8,NN)*10)+r.uniform(0,.5); C=(r.uniform(size=NN)<.6).astype(int); sub=r.uniform(size=NN)<.5; keep=sub|(C==0); size={int(k):int((st==k).sum()) for k in(0,1)}
    for kind in('borgan-i','borgan-ii'):
        try:
            M=sp.CoxPH.fit_case_cohort(X[keep],z[keep],sub[keep],size,c=C[keep],method=kind,sampling_strata=st[keep],tie_method='breslow'); b=np.asarray(M.beta if hasattr(M,'beta') else M.params,float)
            case=C==0
            if kind=='borgan-ii':
                n=np.array([((st==k)&sub).sum() for k in(0,1)]); d=np.array([((st==k)&sub&case).sum() for k in(0,1)]); Nn=np.array([size[0],size[1]]); D=np.array([((st==k)&case).sum() for k in(0,1)]); W=np.where(case,1.,((Nn-D)/(n-d))[st]); T=rows(X[keep],C[keep],np.zeros(keep.sum()),np.zeros(keep.sum()),W[keep],'breslow'); e=slope(T,b,z[keep])
            else:
                wt=np.array([size[k]/((st==k)&sub).sum() for k in(0,1)])[st]; T=[(np.array([i]),np.ones(1),[(1.,np.flatnonzero(sub&(X>=X[i])),wt[sub&(X>=X[i])])]) for i in np.flatnonzero(case)]; e=slope(T,b,z)
            worst[kind]=max(worst[kind],e); cnt[kind]+=1
        except Exception as e: cnt[kind+' '+type(e).__name__+str(e)[:50]]+=1
print({k:float(v) for k,v in worst.items()}); print(dict(cnt))
