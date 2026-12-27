import warnings,numpy as np,surpyval as sp
def say(t,f,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(**k); print(t,"|",m.maximum,[str(x.message)[:200] for x in w])
        except Exception as e: print(t,"|",type(e).__name__,str(e)[:420])
z=np.array([[0.],[0],[1],[1]])
say("running at 0, others found failed",sp.WeibullPH.fit,x=[0,2,3,4],c=[1,-1,-1,-1],Z=z)
say("running at its entry",sp.WeibullPH.fit,x=[2,2,3,4],c=[1,-1,-1,-1],Z=z,tl=[2,0,0,0])
say("one with count 0 running",sp.WeibullPH.fit,x=[9,2,3,4],c=[1,-1,-1,-1],n=[0,1,1,1],Z=z)
say("tr = 8, range to 8",sp.WeibullPH.fit,x=[[3,8],[4,8],[5,5],[2,3]],c=[2,2,1,2],Z=z,tr=[8,8,np.inf,np.inf])
idle=np.array([3,40,11,90,25,60,7,130]); ran=np.array([5,9,7,12,8,6,10,11])
for off in (0.,50.):
  for c in ([1,0]*8,[1,0]*7+[1,1]):
    say(f"tvc {off} last {c[-1]}",sp.WeibullAFT.fit_tvc,i=np.repeat(np.arange(8),2),xl=np.c_[0*idle,idle].ravel(),xr=np.c_[idle,idle+ran].ravel(),c=np.array(c),Z=np.tile([1.,0.],8)[:,None]+off)
