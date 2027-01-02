import sys,os,warnings,numpy as np
sys.path.insert(0,os.environ['P']); import surpyval as sp
x=[11]*9+[1000]+[22]*9+[2000]; tl=[10]*10+[20]*10; Z=[[0.]]*10+[[1.]]*10
T=2*(9*np.log(1.1)+np.log(100)); L=20*np.log(20/T)-20; J=-np.log(x).sum(); print('limit (log age)',L,'in ages',L+J)
for nm in ('LogNormalAFT','LogLogisticAFT','WeibullPH','WeibullAFT','LogNormalPH','LogLogisticPO'):
    if not hasattr(sp,nm): continue
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: q=getattr(sp,nm).fit(x=x,Z=Z,tl=tl); print(nm,q.params,'ll',-q.neg_ll())
        except Exception as ex: print(nm,type(ex).__name__,str(ex)[:300])
        print('   ',[str(a.message)[:200] for a in w if a.category is not FutureWarning])
print([a for a in dir(sp) if 'AFT' in a or 'PO' in a][:30])
