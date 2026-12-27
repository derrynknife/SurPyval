import numpy as np,surpyval as sp; print(np.__version__, np.unique(np.array([[1,2],[1,2]]),axis=0,return_inverse=True)[1].shape)
m=sp.Weibull.fit([3.1,5.7,8.2,11.9]); 
for f in (lambda:m.bootstrap(20,random_state=1).params[:2],lambda:m.cb([5.],method="bca",n_boot=50,random_state=1)):
    try: print(f())
    except Exception as e: print("ERROR",type(e).__name__,str(e)[:150])
