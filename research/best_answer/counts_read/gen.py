import numpy as np
# rows: (lo, hi] of the life; hi=inf running; lo=-1 for "no lower" (from the start). tl entry.
def rows_to_data(sp, d):
    x=np.column_stack([d['xl'],d['xr']]); kw={}
    if d.get('tl') is not None: kw['tl']=d['tl']
    if d.get('tr') is not None: kw['tr']=d['tr']
    if d.get('w') is not None: kw['w']=d['w']
    return sp.SurpyvalData(x,d['c'],d['n'],**kw)
KINDS=dict(exact=[0],right=[0,0,1],any=[0,0,1,-1,2],insp=[1,-1],ints=[2,2,1],mostr=[0,1,1,1,1,1,1,1],left=[0,-1,-1])
def censor(rng,k,kinds,size,ws):
    c=rng.choice(KINDS[kinds],size); 
    lo=k.copy(); hi=k.copy()
    i=c==2; g=np.maximum(1,(k*rng.uniform(0,ws,size)).astype(int))
    lo=np.where(i,np.maximum(k-g,0),k); hi=np.where(i,lo+g+1,k)
    return c,lo.astype(float),hi.astype(float)
def counts(fam,seed):
    rng=np.random.default_rng([77001,['NB','BG','D'].index(fam),seed])
    size=int(rng.choice([1,2,3,4,6,10,20,50,200]))
    kinds=str(rng.choice(list(KINDS)))
    if fam=='NB':
        r=np.exp(rng.uniform(np.log(.03),np.log(100))); m=np.exp(rng.uniform(np.log(.05),np.log(400)))
        k=1+rng.negative_binomial(r,r/(r+m),size)
    elif fam=='BG':
        a,b=np.exp(rng.uniform(np.log(.1),np.log(60),2)); 
        k=rng.geometric(np.clip(rng.beta(a,b,size),1e-3,1))
    k=np.minimum(k,2900)
    nasty=int(rng.integers(0,8))
    if nasty==0: k=np.full(size,int(rng.integers(1,30)))
    if nasty==1: k=np.ones(size,int); k[0]=int(rng.integers(1,40))
    if nasty==2: k=np.minimum(k,int(rng.integers(2,5)))
    c,lo,hi=censor(rng,k,kinds,size,float(rng.choice([.2,1,3])))
    n=rng.integers(1,4,size)
    if rng.random()<.2: n=rng.integers(1,10**int(rng.integers(2,8)),size)
    d=dict(xl=lo,xr=hi,c=c,n=n,opt={})
    if rng.random()<.2: d['w']=np.exp(rng.normal(0,2,size))*10.**rng.uniform(-6,6)
    if fam=='BG' and rng.random()<.4:
        d['tl']=np.minimum(rng.integers(0,6,size),np.where(c==2,lo,np.where(c==1,lo,lo-1))).astype(float)
    u=rng.random()
    if u<.15 and d.get('tl') is None:
        z=int(rng.integers(1,6)); 
        for q in ('xl','xr','c'): d[q]=np.append(d[q],np.zeros(z))
        d['n']=np.append(d['n'],np.ones(z,int)); 
        if d.get('w') is not None: d['w']=np.append(d['w'],np.full(z,np.median(d['w'])))
        d['opt']={'zi':True}
    elif u<.3:
        d['opt']={'fixed':{('r' if fam=='NB' else str(rng.choice(['a','b']))):float(np.exp(rng.uniform(-2,3)))}}
        if fam=='NB' and rng.random()<.3: d['opt']={'fixed':{'p':float(rng.uniform(.05,.95))}}
    d['c']=d['c'].astype(int); return d
def hypo(seed):
    rng=np.random.default_rng([77002,seed])
    size=int(rng.choice([1,2,3,4,6,10,20,60])); kinds=str(rng.choice(list(KINDS)))
    eps=10**rng.uniform(-5,0); lam=10**rng.uniform(-6,6)
    x=(rng.exponential(1,size)+rng.exponential(eps,size))/lam
    c=rng.choice(KINDS[kinds],size); w=x*rng.choice([.01,.3,3])*rng.uniform(.1,1,size)
    lo=x.copy(); hi=np.where(c==2,x+w,x)
    if rng.random()<.2: lo=np.where(c==2,0,lo)
    n=rng.integers(1,4,size)
    if rng.random()<.2: n=rng.integers(1,10**int(rng.integers(2,8)),size)
    if rng.random()<.35 :  # grouped: one grid of ages, expected counts
        g=np.sort(rng.exponential(1,int(rng.integers(2,7))))*rng.choice([.05,1,2])
        S=(np.exp(-g)-eps*np.exp(-g/eps))/(1-eps) if eps<1 else np.exp(-g)
        S=np.concatenate([[1],S,[0]]); N=10**rng.uniform(1,7); e=np.concatenate([[0],g/lam])
        n=np.round(N*-np.diff(S)).astype(int)
        lo=e.copy(); hi=np.append(e[1:],e[-1]); c=np.full(e.size,2); c[-1]=1
        ok=n>0; lo,hi,c,n=lo[ok],hi[ok],c[ok],n[ok]
    d=dict(xl=lo,xr=hi,c=c.astype(int),n=n,opt={'stages':2})
    if rng.random()<.15: d['w']=np.exp(rng.normal(0,2,len(c)))*10.**rng.uniform(-6,6)
    return d
DF=['Weibull','LogNormal','LogLogistic','Exponential','Rayleigh','BirnbaumSaunders','Gamma']
def disc(seed):
    rng=np.random.default_rng([77003,seed]); fam=DF[seed%7]
    size=int(rng.choice([1,2,3,4,6,10,20,60])); kinds=str(rng.choice(list(KINDS)))
    sc=np.exp(rng.uniform(0,5)); k=np.ceil(sc*rng.weibull(np.exp(rng.uniform(-1,2)),size)).astype(int)
    k=np.clip(k,1,10**6)
    nasty=int(rng.integers(0,8))
    if nasty==0: k=np.full(size,int(rng.integers(1,30)))
    if nasty==1: k=np.minimum(k,3)
    c,lo,hi=censor(rng,k,kinds,size,float(rng.choice([.2,1,3])))
    n=rng.integers(1,4,size)
    if rng.random()<.15: n=rng.integers(1,10**int(rng.integers(2,7)),size)
    d=dict(xl=lo,xr=hi,c=c,n=n,opt={},fam=fam)
    if rng.random()<.15: d['w']=np.exp(rng.normal(0,1,size))*10.**rng.uniform(-6,6)
    u=rng.random()
    if u<.2: d['opt']['lfp']=True
    elif u<.45:
        if rng.random()<.8:
            z=int(rng.integers(1,6))
            for q in ('xl','xr','c'): d[q]=np.append(d[q],np.zeros(z))
            d['n']=np.append(d['n'],np.ones(z,int))
            if d.get('w') is not None: d['w']=np.append(d['w'],np.full(z,np.median(d['w'])))
        d['opt']['zi']=True
        if rng.random()<.35: d['opt']['lfp']=True
    elif u<.65:
        import surpyval as sp
        nm=getattr(sp,fam).parameter_names
        if len(nm)>1:
            q=str(rng.choice(nm)); v=float(np.exp(rng.uniform(-1,1.5)))
            if q in('alpha','mu') and fam in('Weibull','LogLogistic'): v=float(max(1,np.round(np.median(k)*rng.choice([.5,1,2]))))
            if q=='mu' and fam=='LogNormal': v=float(np.log(np.median(k))+rng.normal(0,.5))
            d['opt']['fixed']={q:v}
    elif u<.8 :
        t=np.minimum(rng.integers(0,6,size),np.where(c==1,lo,np.where(c==2,lo,lo-1))); d['tl']=t.astype(float)
        if rng.random()<.4 and not np.any(c==1): d['tr']=hi+rng.integers(0,9,size)
    d['c']=d['c'].astype(int); return d
def make(fam,seed):
    return hypo(seed) if fam=='H' else disc(seed) if fam=='D' else counts(fam,seed)
