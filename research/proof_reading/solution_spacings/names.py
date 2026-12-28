import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
for nm,x,c,k in (("LogLogistic",[3,3,2,5],[1,-1,1,0],[2,2,2,1]),("LogNormal",[2,5,3],[1,1,-1],[2,1,2]),("Weibull",[2,3,5,5],[1,-1,0,-1],[1,1,1,2]),("Normal",[2,3,3,5],[-1,-1,1,-1],[2]*4),("Weibull",[4,7,9],[0,0,1],[1]*3),("Weibull",[4,4,9],[0,0,1],[1]*3)):
    M=getattr(sp,nm).fit(np.array(x,float),c=c,n=k,how="MPS"); q=M.solution.count_optima(); z=M.maximum_check(); print(nm,c,"| count:",q.how,q.theorem,"| check:",z.status,z.theorem,"/",z.exists_theorem,"| exists",M.maximum_exists)
    # peaks from many starts
