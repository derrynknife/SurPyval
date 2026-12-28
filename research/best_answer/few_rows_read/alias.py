import numpy as np, warnings; warnings.simplefilter("ignore")
import surpyval as sp
G=sp.GeneralizedF; x=np.array([.5,1.,3.])
Q=np.array(1.0); P=np.array(0.5)
a=G.log_sf(x,0.,1.,Q,P).copy(); Q[...]=2.0
b=G.log_sf(x,0.,1.,Q,P); c=G.log_sf(x,0.,1.,2.0,.5)
print("0-d changed in place:",b,"want",c,np.array_equal(b,c))
th=np.array([0.,1.,1.,.5]); a=G.log_sf(x,*th); th[2]=2; print("vector changed in place ok:",np.array_equal(G.log_sf(x,*th),c))
d=G.log_sf(x,0.,1.,-0.0,.5); e=G.log_sf(x,0.,1.,0.0,.5); print("-0:",np.array_equal(d,e))
