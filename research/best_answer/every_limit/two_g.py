import sys,os,warnings,numpy as np
sys.path.insert(0,os.environ['P']); import surpyval as sp
from peaks3 import P
v=np.array([5,4,3,100,80,60])/20; t=np.array([0,2,0,0,40,0])/20
kw=dict(c=[-1,1,0]*2,n=[100,50,10,10,5,1],Z=[[0.]]*3+[[1.]]*3)
for nm in('GumbelPH','WeibullPH','WeibullAFT'):
    x,tl=(v,t) if nm=='GumbelPH' else (np.exp(v),np.exp(t))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: q=getattr(sp,nm).fit(x=x,tl=tl,**kw); print(nm,q.params,-q.neg_ll()+(np.log(np.exp(v[2]*10+v[5])) if nm!='GumbelPH' else 0))
        except Exception as e: print(nm,type(e).__name__,str(e)[:200])
        print('  ',[str(a.message)[:330] for a in w if a.category is not FutureWarning])
W=(10,5,1); print('peaks',[10*P(b,W)+P(20*b,W)+11*np.log(20) for b in (.1382,.6411,1.1509)],'shape',[20*b for b in(.1382,1.1509)])
