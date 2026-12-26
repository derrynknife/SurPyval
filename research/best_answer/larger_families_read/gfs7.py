# GeneralizedF: _along against the two-tailed laws, as it is and with an interval integrated only where z moves by up to 3 (else the two tails)
import numpy as np,sys
from surpyval.univariate.parametric import _shape_profile as P,_generalized_f_maximum as F
old=P._log_between
if sys.argv[2]=='mend':
    def new(law,w1,w2,q):
        if not isinstance(law,F._TwoShapes): return old(law,w1,w2,q)
        sd=law._of(q)[3]; wide=sd*(w2-w1)>3; v,e=old(law,w1,w2,q)
        a,b=law.tails(w1,q); c,d=law.tails(w2,q); by=a<d; big=np.where(by,a,d); gone=np.where(by,c,b)-big; sh=-np.expm1(np.minimum(gone,0)); t=big+np.log(sh); te=(law.tail*(np.abs(big)+1)+law.tail*(np.abs(big+gone)+1)*np.exp(gone))/sh
        return np.where(wide,t,v),np.where(wide,te,e)
    P._log_between=new
exec(open('bounds.py').read())
