"""fit_best, bootstrap, saved models, on both trees: python lfb.py save|read dir"""
import sys,json,time,warnings,numpy as np,surpyval as sp,os
warnings.simplefilter('ignore'); D=sys.argv[2]; os.makedirs(D,exist_ok=True)
def data(s):
    rng=np.random.default_rng([515,s]); n=int(rng.choice([8,12,25,60])); x=np.round(10*[rng.weibull(1.5,n),rng.gamma(2,size=n),np.exp(.5*rng.normal(size=n)),rng.beta(2,2,n)][s%4],3)+.01
    kw=dict(x=x)
    if s%3: e=np.quantile(x,rng.uniform(.5,.9)); kw=dict(x=np.minimum(x,e),c=(x>e)*1)
    return kw
def T(f):
    t=time.time()
    try: r=f()
    except Exception as e: r=type(e).__name__+': '+str(e)[:300]
    return r,round(time.time()-t,2)
for s in range(1,9):
    kw=data(s)
    def fb():
        m=sp.fit_best(**kw); return [m.dist.name,round(float(m.neg_ll()),5),m.maximum]
    for f in ('ExpoWeibull','GeneralizedGamma'):
        def boot():
            m=getattr(sp,f).fit(**kw); q=float(np.median(kw['x'])); return [m.maximum]+np.round(np.ravel(m.cb([q],on='sf',method='bootstrap',random_state=1,n_boot=20)),5).tolist()
        print('BOOT',f,s,T(boot))
        def sv():
            if sys.argv[1]=='save':
                m=getattr(sp,f).fit(**kw); open(f'{D}/{f}{s}.json','w').write(m.to_json()); q=float(np.median(kw['x'])); return [m.maximum]+np.round(np.concatenate([np.ravel(v) for v in (m.sf([q]),m.qf([.1]),m.cb([q],on='sf'),m.param_cb(m.parameter_names[0]) if hasattr(m,'parameter_names') else [0.])]),6).tolist()
            m=sp.from_json(open(f'{D}/{f}{s}.json').read()); q=float(np.median(kw['x'])); return [m.maximum]+np.round(np.concatenate([np.ravel(v) for v in (m.sf([q]),m.qf([.1]),m.cb([q],on='sf'),m.param_cb(m.parameter_names[0]) if hasattr(m,'parameter_names') else [0.])]),6).tolist()
        print('MODEL',f,s,T(sv))
