import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); from surpyval.multivariate import Gaussian,Clayton,Independence
x=np.array([1.1,.85,.9,1.2,2.]); a=sp.Weibull.fit(x,c=[-1,0,0,0,0],tl=[.7,0,0,0,0]); b=sp.Weibull.fit(np.c_[[.7,.85,.9,1.2,2.],x],c=[2,0,0,0,0],tl=[.7,0,0,0,0]); print("one life: left-censored with an entry",a.params,a.neg_ll()," in the window from its entry",b.params,b.neg_ll())
# independent lives: the copula's part should be that of the two lives apart
W=sp.Weibull.from_params([1.,1.]); inf=np.inf
for y,e in ((1.1,.7),(3.,2.5)):
    X=np.array([[1.,y],[.8,.85],[.5,.9]]); c=np.zeros((3,2),int); c[0,1]=-1; t=np.full((3,2,2),[-inf,inf]); t[0,:,0]=[.6,e]
    m=Clayton.fit(X,c=c,t=t,margins=[W,W]); th=1e-9; d=[m.copula._prepare_dim(W,X[:1,q],c[:1,q],X[:1,q],X[:1,q],t[:1,q,0],t[:1,q,1]) for q in (0,1)]
    print("pair, entry at",e,"seen failed by",y,": independent, the row's part of the copula likelihood %.5f"%(-m.copula.neg_ll([1e-6],d,np.ones(1))),"right %.5f"%(np.log(W.df(1.))+np.log(W.ff(y)-W.ff(e))-np.log(W.sf(.6)*W.sf(e))),"so a chance of %.3f"%np.exp(-m.copula.neg_ll([1e-6],d,np.ones(1))-float(np.log(W.df(1.)/W.sf(.6)))),m.maximum)
