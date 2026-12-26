import surpyval as sp,numpy as np,warnings
from surpyval.univariate.competing_risks import ParametricCompetingRisks as P
from surpyval.univariate.competing_risks import _alone
warnings.simplefilter('ignore')
g=sp.Gompertz.from_params([-1.,.1]); print('Gompertz shape -1 rate .1: chance by 3, 30, 3000:',g.ff([3.,30.,3000.]))
def t(n,x,c,e,d):
    try: m=P.fit(x,e,c=c,dist=d); print(n,m.maximum,m.params)
    except Exception as q: print(n,type(q).__name__,str(q)[:160])
W,N,G=sp.Weibull,sp.Normal,sp.Gompertz
t('running at 0, Normal and Weibull',[3,3,3,0],[-1,-1,1,1],['a','b',None,None],{'a':N,'b':W})
t('running at -1',[3,3,3,-1],[-1,-1,1,1],['a','b',None,None],{'a':N,'b':W})
t('Gompertz one look',[3,3,3,3],[-1,-1,1,1],['a','b',None,None],{'a':G,'b':G})
t('Gompertz alone, one look',[3,3,3,3],[-1,-1,1,1],['a','a',None,None],G)
