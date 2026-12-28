import warnings,numpy as np,surpyval as sp; from surpyval.univariate.regression.additive_hazards import aalen_additive as A; warnings.simplefilter("ignore")
def one(k,m,wh=1.):  # m units at Z=1, k of them fail together at 10
    x=[10]*k+[20]*(m-k)+[30]*8; Z=[[1]]*m+[[0]]*8; c=[0]*k+[1]*(m-k)+[0]*8; w=[wh]*k+[1.]*(m-k)+[1.]*7+[1.0001]
    M=sp.AalenAdditive.fit(x,Z,c=c,w=w); return M.B[0][1],M._B_cov[0][1,1]
print("k of 10 fail at once: B, variance, the count's variance k/100"); [print(k,*one(k,10),k/100) for k in (1,5,8,9,10)]
print("two of the weight 100 fail at once, one of the weight 1 is left:",one(2,3,100.),"counts:",2*(100/201)**2)
# x of 1 and 2 failing together, nobody left who tells: outside Theorem 2 (c)
M=sp.AalenAdditive.fit([10,10,30,30,40],[[1],[2],[0],[0],[0]],w=[1,1.,1,1,1.001]); A._OWN_SAY=np.inf; O=sp.AalenAdditive.fit([10,10,30,30,40],[[1],[2],[0],[0],[0]],w=[1,1.,1,1,1.001]); print("covariates 1 and 2 together: now",M._B_cov[0][1,1],"residuals",O._B_cov[0][1,1])
A._OWN_SAY=.5
