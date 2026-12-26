import surpyval as sp,numpy as np,warnings,io
print(sp.__file__)
def t(name,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try: r=f(); r=np.asarray(r).tolist() if not isinstance(r,(str,dict)) else str(r)[:140]
        except Exception as e: r=type(e).__name__+': '+str(e)[:130]
    print('  ',name,'->',str(r)[:170],'| W',[str(w.message)[:80] for w in W][:2])
for D,x0,xs in ((sp.Geometric,1,[1,2,3]),(sp.Poisson,0,[0,1,2])):
    print(D.name)
    m=None
    def fit(**k):
        global m
        m=D.fit([x0]*5,**k); return [*m.params,m.maximum,m.maximum_gap]
    t('fit',lambda:[str(q) for q in fit()]); M=m
    for q in ('sf','ff','df','hf','Hf'): t(q,lambda:getattr(M,q)(np.array([x0-1,*xs],float)))
    t('qf',lambda:M.qf([0,.1,.5,1])); t('mean',M.mean); t('var',lambda:M.var()); t('random',lambda:M.random(4)); t('entropy',lambda:M.entropy()); t('aic',lambda:[M.aic(),M.bic(),M.neg_ll()])
    p=D.parameter_names[0]
    for me in ('wald','lr','exact','bootstrap'): t('param_cb '+me,lambda:M.param_cb(p,method=me))
    t('cb sf',lambda:M.cb([xs[1]],on='sf')); t('cb lr',lambda:M.cb([xs[1]],on='sf',method='lr')); t('se',lambda:M.standard_errors()); t('repr',lambda:repr(M).replace('\n',' / ')); t('roundtrip',lambda:sp.from_dict(M.to_dict()).params); t('from_params',lambda:D.from_params([float(x0)]).sf(xs)); t('conditional',lambda:M.cs(1,1)); t('plot',lambda:str(type(M.plot())))
    t('left',lambda:D.fit([x0,x0+3],c=[0,-1]).params); t('w',lambda:D.fit([x0]*3,w=[1,2,.5]).params); t('late',lambda:[str(D.fit([x0]*3,tl=[x0-1]*3).params)]); t('int',lambda:D.fit([[x0-1,x0+2]],c=[2]).params); t('MPP',lambda:D.fit([x0]*4,how='MPP').params); t('MOM',lambda:D.fit([x0]*4,how='MOM').params); t('fixed',lambda:D.fit([x0]*4,fixed={p:.5}).params)
    t('lfp',lambda:str((D.fit([x0]*4+[x0+3],[0]*4+[1],lfp=True).params)))
    t('hr',lambda:D.fit([x0]*4,hr=2.).params)
