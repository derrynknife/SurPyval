"""baseline_slopes at values where a python float raises: dev's autograd gave inf or nan, and the search went on."""
import numpy as np,warnings; warnings.simplefilter('ignore')
from surpyval.recurrent import HPP,CoxLewis,CrowAMSAA,Duane
from surpyval.recurrent._baseline_slopes import baseline_slopes
x=np.array([1.,20.])
for d,p in [(CrowAMSAA,[0.,1.]),(CrowAMSAA,[1.,0.]),(CrowAMSAA,[5e-324,1.]),(CrowAMSAA,[1e-200,3.]),(CrowAMSAA,[1e300,1e10]),(Duane,[0.,1.]),(Duane,[1.,0.]),(Duane,[400.,1e-3]),(HPP,[0.]),(CoxLewis,[-800.,.1]),(CoxLewis,[800.,-.1]),(CoxLewis,[0.,-1e300])]:
    try: r=baseline_slopes(d,p,x,x,np.ones(2))
    except Exception as e: r=repr(e)
    print(type(d).__name__,p,r)
