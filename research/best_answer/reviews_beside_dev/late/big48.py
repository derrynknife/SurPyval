import numpy as np,warnings,surpyval as sp,time
x=[3.1,6.1,5.1,12.1,18.1,10.1,2.1,5.1,7.1,.1]; c=[0,1,0,0,0,0,0,1,0,0]; tl=[0,1,1,1,1,0,0,1,1,0]; g=[0,0,0,1,1,1,2,2,2,3]; Z=np.array([[0,1,0,1,0,0,1,1,1,0]]).T
with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); m=sp.WeibullFrailty.fit(x,Z=Z,c=c,groups=g,tl=tl); print(m.params,-m._neg_ll,m.maximum)
q=45; G=np.concatenate([np.array(g)+4*i for i in range(q)])   # 450 rows: the same groups over
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always"); t=time.time(); m=sp.WeibullFrailty.fit(np.tile(x,q),Z=np.tile(Z,(q,1)),c=np.tile(c,q),groups=G,tl=np.tile(tl,q)); print(m.params,-m._neg_ll,m.maximum,"%.2f"%(time.time()-t),[str(w.message)[-360:] for w in W]); t=time.time(); print(str(m.maximum_check()),"%.2f"%(time.time()-t))
