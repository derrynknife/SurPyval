import surpyval as sp,warnings; warnings.simplefilter("ignore"); I=float("inf")
M=sp.Uniform.fit([7.6,5.6,1.8],n=[1,6,1],tr=[8.1,6.0,2.3],lfp=True); print(M.optimizer,M.params,M.lfp_p,-M.neg_ll())
x=[3.,5,8,6,12];c=[0,0,0,1,1]
M=sp.Uniform.fit(x,c=c,n=[1,50,1,5,5],tr=[I,5.5,I,I,I],lfp=True); print(M.optimizer,M.params,M.lfp_p,-M.neg_ll())
