"""Limits that hold the best value: is it found, in any unit of the covariates or the ages?"""
import sys,time,json,warnings,numpy as np,surpyval as sp
import autograd.numpy as anp
T=time.time(); np.seterr(all='ignore'); out=open(sys.argv[3],'w'); part=int(sys.argv[1])
def fitter(D,lim,V):
    st=np.array([lo+(1./v if hi is None else .3*(hi-lo)) for (lo,hi),v in zip(lim,V)])
    return sp.ProportionalHazardsFitter('PH',D,phi_name='mine',phi=lambda Z,*params: anp.exp(anp.dot(Z,anp.array(params))),phi_bounds=lim,phi_param_map=lambda Z:{'b%d'%i:i for i in range(Z.shape[1])},phi_init=lambda Z:st)
for s in range(part,100000,2):
    if time.time()-T>float(sys.argv[2]): break
    r=np.random.default_rng([4747,s]); n=int(r.choice([12,30,100])); p=int(r.choice([1,2],p=[.7,.3])); f=str(r.choice(['Weibull','Exponential','LogNormal','Gamma','LogLogistic'])); D=getattr(sp,f)
    U=10.**r.choice([-6,-3,0,0,3,6]); V=10.**r.choice([-6,-3,0,0,3,6],p); b=r.choice([-1.,.3,1.],p); Z=r.normal(size=(n,p)); x=r.weibull(1.7,n)*np.exp(-Z@b/1.7)*10; e=np.quantile(x,.8); c=(x>e)*1; x=np.minimum(x,e)
    rec=dict(name=f'{s} {f} n={n} p={p} U={U:g} V={V.tolist()}')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: best=sp.PH(D).fit(x,Z,c=c)
        except Exception as ex: continue
        if best.maximum not in('verified','not proven'): continue
        q=np.asarray(best.params)[-p:]; mode=str(r.choice(['near','wide','one','off'])); lim=[]
        for i in range(p):
            a=q[i]; h=float(10.**r.uniform(-3,1)); lo,hi=dict(near=(a-h*r.uniform(.01,1),a+h*r.uniform(.01,1)),wide=(-50.,50.),one=(a-h,None),off=(a-h*.5,a+30.))[mode]
            lim.append((lo/V[i],None if hi is None else hi/V[i]))
        rec['mode']=mode; w.clear()
        try:
            m=fitter(D,tuple(lim),V).fit(x*U,Z*V,c=c); d=int(np.sum(c==0)); own=float(m.neg_ll())-d*np.log(U); rec.update(label=str(m.maximum),short=own-float(best.neg_ll()),b=(np.asarray(m.params)[-p:]*V).tolist(),best=q.tolist(),lim=[[lo*V[i],None if hi is None else hi*V[i]] for i,(lo,hi) in enumerate(lim)])
        except Exception as ex: rec.update(error=type(ex).__name__+str(ex)[:200])
    rec['warn']=[str(v.message)[:160] for v in w]; out.write(json.dumps(rec)+'\n'); out.flush()
