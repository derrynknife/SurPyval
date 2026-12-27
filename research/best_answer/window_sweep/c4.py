import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); inf=np.inf
# c=1 with tr: every such unit failed in (x, tr]
x=np.array([2.,4,5,7,3,6,8,9]); c=np.array([0,0,0,0,1,1,0,1]); tr=np.array([inf,12,inf,12,12,10,inf,12])
X=np.column_stack([x,x]); X[4,1],X[5,1],X[7,1]=12,10,12; C=np.where(c==1,2,0)
for a,b in((x,c),(X,C)):
    m=sp.Turnbull.fit(a,c=b,tr=tr); w=sp.Weibull.fit(a,c=b,tr=tr); T=[3.5,5.5,8]
    print("Turnbull sf",np.round(m.sf(T),5),"cb",np.round(m.cb(T),4).tolist(),"| Weibull neg_ll",round(w.neg_ll(),6),"aic_c",round(w.aic_c(),4),"bic",round(float(w.bic()),4))
# rows (x, tr] that say nothing but the window: c=1 at just above tl -> is it a no-information row?
