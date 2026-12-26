import warnings,numpy as np,surpyval as sp
def t(n,f):
    print('\n##',n)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f()
        except Exception as e: print(type(e).__name__,str(e)); return
        print(m); print('exists',getattr(m,'maximum_exists','-')); [print('W:',q.message) for q in w]
        try: print('check:',m.maximum_check())
        except Exception as e: print(type(e).__name__,e)
r=np.random.default_rng(8)
x=np.round(r.weibull(2,20)*100,1)
t('GG censored',lambda:sp.GeneralizedGamma.fit(np.minimum(x,90),c=(x>90)*1))
t('EW',lambda:sp.ExpoWeibull.fit(np.random.default_rng(5).weibull(2,50)*100))
t('two failures GG',lambda:sp.GeneralizedGamma.fit([3,5,9,9,9,9],c=[0,0,1,1,1,1]))
t('two failures EW',lambda:sp.ExpoWeibull.fit([3,5,9,9,9,9],c=[0,0,1,1,1,1]))
t('two failures EW 2',lambda:sp.ExpoWeibull.fit([3,5,1,2,2,4],c=[0,0,1,1,1,1]))
t('Beta4',lambda:sp.Beta4.fit(np.random.default_rng(3).beta(3,4,40)*10))
t('Uniform tr',lambda:sp.Uniform.fit([2,3,5],tr=[2,9,9]))
t('GF',lambda:sp.GeneralizedF.fit(np.round(r.weibull(1.5,12)*10,2)))
