import sys,os,warnings,numpy as np
sys.path.insert(0,os.environ['P']); import surpyval as sp
x=[11]*9+[1000]+[22]*9+[2000]; tl=[10]*10+[20]*10; Z=[[0.]]*10+[[1.]]*10
for nm,m in (('AFT LL',lambda:sp.AFT(sp.LogLogistic)),('PO LL',lambda:sp.PO(sp.LogLogistic)),('one LL',None),('one LN',None)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            q=m().fit(x=x,Z=Z,tl=tl) if m else (sp.LogLogistic if 'LL' in nm else sp.LogNormal).fit(x=x[:10],tl=tl[:10]); print(nm,q.params,'ll',-q.neg_ll())
        except Exception as ex: print(nm,type(ex).__name__,str(ex)[:260])
        print('   ',[str(a.message)[:260] for a in w if a.category is not FutureWarning])
