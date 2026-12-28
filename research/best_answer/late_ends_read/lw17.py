# how long maximum_check() takes, sample by sample (those of lw16.py)
import warnings,numpy as np,surpyval as sp,time,sys; warnings.simplefilter("ignore")
src=open("../lw16.py").read(); a=src.index("    r=np.random"); b=src.index("    t=time.time(); c=f.maximum")
body=src[a:b].replace("C[type(e).__name__]+=1; continue","print(s,type(e).__name__); f=None")
for s in map(int,sys.argv[1].split(",")):
    exec("if 1:\n"+body); 
    if f is None: continue
    t=time.time(); c=f.maximum_check(); print(s,nm,"%g"%E,f.maximum,c.status,"%.1fs"%(time.time()-t),c.why[:90],flush=True)
