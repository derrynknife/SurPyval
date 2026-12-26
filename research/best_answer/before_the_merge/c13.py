import surpyval as sp,time,warnings,autograd.numpy as np
def t(n,f):
    a=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); r=f'{m.maximum} {np.asarray(m.params)}'
        except Exception as e: r=type(e).__name__+' '+str(e)[:210]
    print('%s | %.1f s | %s | %s'%(n,time.time()-a,r,[str(q.message)[:90] for q in w]),flush=True)
P=sp.PromotionTime
t('PT Gamma plain',lambda:P(sp.Gamma).fit([2,3,4,9],c=[1,1,1,0]))
t('PT Gamma late',lambda:P(sp.Gamma).fit([2,3,4,9],c=[1,1,1,0],tl=[0,1,0,0]))
t('PT Weibull lfp',lambda:P(sp.Weibull).fit([2,3,4,9],c=[1,1,1,0],lfp=True))
t('PT Weibull late',lambda:P(sp.Weibull).fit([5,5,7,9],c=[0,0,1,1],tl=[0,1,0,0]))
t('PT LogNormal two',lambda:P(sp.LogNormal).fit([5,7,7,9],c=[0,0,1,1]))
H=lambda x,a,b:(x/a)**.5+(x/b)**4
for nm in('Weibull','MyLaw'):
    t('custom '+nm,lambda:sp.CustomDistribution(nm,H,['a','b'],[(0,None),(0,None)],(0,np.inf)).fit([3,3,3]))
    t('custom one failure '+nm,lambda:sp.CustomDistribution(nm,H,['a','b'],[(0,None),(0,None)],(0,np.inf)).fit([3,4,5],c=[0,1,1]))
t('Geometric ones',lambda:sp.Geometric.fit([1,1,1])); t('Poisson zeros',lambda:sp.Poisson.fit([0,0,0]))
t('Hypo3 two',lambda:sp.Hypoexponential(3).fit([2,5]))
t('NB two',lambda:sp.NegativeBinomial.fit([2,5])); t('NB no overdisp',lambda:sp.NegativeBinomial.fit([4,5,5,6,5]))
t('BG',lambda:sp.BetaGeometric.fit([1,1,2,3,2,1,4])); t('BG no',lambda:sp.BetaGeometric.fit([5,5,6,5]))
t('Disc Weibull 2',lambda:sp.Discretize(sp.Weibull).fit([3,3,4])); t('DW',lambda:sp.DiscreteWeibull.fit([3,3,4]))
