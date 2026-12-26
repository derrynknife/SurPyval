"""python far.py part seconds out: regressions with a covariate far from 0, and near it"""
import sys,json,time,warnings,numpy as np,surpyval as sp
T=time.time(); part,secs,out=int(sys.argv[1]),float(sys.argv[2]),open(sys.argv[3],'w'); np.seterr(all='ignore')
for s in range(part,100000,2):
    if time.time()-T>secs: break
    r=np.random.default_rng([6161,s]); n=int(r.choice([6,9,14,25,60],p=[.2,.3,.25,.15,.1])); p=int(r.choice([1,2],p=[.8,.2])); far=float(r.choice([0,20,60,300,-100],p=[.1,.25,.25,.25,.15]))
    core=r.random()<.7; fam=str(r.choice(['LogLogistic','Logistic'])) if core else str(r.choice(['Weibull','LogNormal','Normal','Gamma','Gumbel','GumbelLEV'])); kind='PH' if core or r.random()<.5 else str(r.choice(['PO','AFT','AL' if 0 else 'AFT']))
    x=np.round([r.weibull(1.5,n)*10+1,np.exp(r.normal(1,.5,n)),np.abs(r.normal(20,5,n))+.1][s%3],1)+.1; c=(r.random(n)<.2).astype(int); Z=np.round(r.normal(size=(n,p)),1) if r.random()<.6 else r.integers(0,2,(n,p)).astype(float)
    if r.random()<.3: Z[np.argmin(x),0]=-6.; c[np.argmin(x)]=0
    Z=Z+far; kw={}
    if r.random()<.12: kw['w']=r.uniform(.3,3,n)
    if r.random()<.12: kw['n']=r.integers(1,4,n)
    if r.random()<.1: kw['tl']=np.where(r.random(n)<.5,x*.4,0.)
    t=time.time(); D=getattr(sp,fam); rec=dict(name=f'{s} {kind} {fam} far={far:g} n={n} p={p} {"".join(kw)}')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=getattr(sp,kind)(D).fit(x,Z,c=c,**kw); q=np.asarray(m.params,float); k=len(D.param_map) if hasattr(D,'param_map') else 2
            e=np.asarray(D.qf(np.array([.01,.99]),*q[:k]),float); lg=D.support[0]==0; e=np.log(e) if lg else e; u=np.log(x) if lg else x
            rec.update(label=str(m.maximum),ll=-float(m.neg_ll()),params=q.tolist(),width=float((e[1]-e[0])/np.ptp(u)),time=time.time()-t,more=[np.ravel(m.sf(np.median(x),Z[0])).tolist()])
            if hasattr(m,'maximum_check') and rec['label']=='local maximum':
                try: g=m.maximum_check(); rec['check']=[g.status,g.by,None if g.params is None else np.ravel(g.params).tolist(),m.neg_ll()-m.model.neg_ll(m.data,*g.params) if g.params is not None else None]
                except Exception as ex: rec['check']=['ERR '+str(ex)[:200]]
                try: q=getattr(sp,kind)(D).fit(x,Z,c=c,center=True,**kw); rec['cen']=[q.maximum,-float(q.neg_ll()),len(w)]
                except Exception as ex: rec['cen']=['ERR '+str(ex)[:200]]
        except Exception as ex: rec.update(error=type(ex).__name__,text=str(ex)[:300],time=time.time()-t)
    rec['warn']=[str(v.message)[:500] for v in w]; out.write(json.dumps(rec)+'\n'); out.flush()
