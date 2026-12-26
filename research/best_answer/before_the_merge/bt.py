import surpyval as sp,numpy as np,warnings,time
def t(n,f):
    a=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=type(e).__name__+' '+str(e)[:200]
    print(n,r,'%.0f s'%(time.time()-a),[str(q.message)[:200] for q in w],flush=True)
x=[2.1,3.4,4.,5.5,9,9,9,9]; c=[0,0,0,0,1,1,1,1]
for f in('ExpoWeibull','GeneralizedGamma'):
    t('boot '+f,lambda:np.round(getattr(sp,f).fit(x,c=c).cb([4.],on='sf',method='bootstrap',random_state=2,n_boot=25),4))
def fb():
    m=sp.fit_best([3,5,9,9,9,9],c=[0,0,1,1,1,1]); return m.dist.name,round(float(m.neg_ll()),5)
t('fit_best two failures',fb)
