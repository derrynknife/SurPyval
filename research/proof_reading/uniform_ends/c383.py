import surpyval as sp,warnings; warnings.simplefilter("ignore"); I=float("inf")
M=sp.Uniform.fit([1.7,8.2,2.6,3.6,3.1,4.6],c=[0,0,0,0,0,1],n=[1,5000,1,1,38,1],tr=[I,8.6,I,I,4.0,I],lfp=True); print(M.optimizer,M.params,M.lfp_p,-M.neg_ll(),M.maximum)
