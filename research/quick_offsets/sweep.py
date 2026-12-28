import sys,numpy as np,warnings,time,json,models as Q,signal
from surpyval.univariate.parametric import _likelihood_ratio_extended as E, _quick_offsets as O
def late(*a): raise TimeoutError
signal.signal(signal.SIGALRM,late)
out=open(sys.argv[3],'w')
for k in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([2521,77,k]); name=str(r.choice(['Weibull','LogNormal','LogLogistic','Gamma'])); n=int(r.choice([8,12,20,40,80]))
    par={'Weibull':(20,float(r.choice([1.5,2.5,5]))),'LogNormal':(3,float(r.choice([.2,.5,1.]))),'LogLogistic':(20,float(r.choice([2,4,8]))),'Gamma':(float(r.choice([1.5,4,10])),.2)}[name]
    rows='x' if name=='Gamma' or r.random()<.6 else 'mixed'; run=None if name=='Gamma' or r.random()<.5 else float(r.choice([26,35]))
    s=Q.draw(1000+k,name,n,*par,float(r.choice([0,10,1000])),run=None if run is None else run,rows=rows,counts=bool(r.random()<.3),offset=True)
    if run and (s.c==1).all(): continue
    try: s.fit()
    except Exception as e: continue
    al=float(r.choice([.01,.05,.2])); x=float(np.quantile(s.lo,float(r.choice([.02,.3,.7,1])))); asks=[('param',s.names()[int(r.integers(3))]),('sf',x),(['q',float(r.choice([.01,.1,.9]))],['hf',x],['df',x],['mean',None],['mrl',x])[int(r.integers(5))]]
    for what,at in asks:
        res=[]
        for quick in (True,False):
            m=s.fit(); E.ExtendedLikelihoodRatio._lr_quick=quick; kw=dict(alpha_ci=al,method='lr'); t=time.time(); signal.alarm(120)
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter('always')
                try: v=np.ravel({'param':lambda:m.param_cb(at,**kw),'sf':lambda:m.cb([at],**kw),'hf':lambda:m.cb([at],on='hf',**kw),'df':lambda:m.cb([at],on='df',**kw),'q':lambda:m.quantile_cb(at,**kw),'mean':lambda:m.mean_cb(**kw),'mrl':lambda:m.mrl_cb(at,**kw)}[what]()).tolist()
                except TimeoutError: v='late'
                except Exception as e: v=type(e).__name__+str(e)[:80]
            signal.alarm(0); why=''
            if quick:
                e=m.__dict__.get('_lr_extended_search'); why=sorted(set([x for x in (e[1].__dict__.get('_lr_quick_offsets',{}).values() if e else []) if isinstance(x,str)]+list((e[1].__dict__.get('_lr_not_quick',{}) if e else {}).values())))
            res.append([v,time.time()-t,sorted({str(w.message)[:200] for w in W if w.category in(UserWarning,RuntimeWarning)}),why])
        est=None
        out.write(json.dumps([k,name,n,rows,run,al,what,at,m.maximum,s.phi(m).tolist(),res],default=str)+'\n'); out.flush()
