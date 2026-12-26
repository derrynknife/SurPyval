import warnings,numpy as np
from surpyval import *
from surpyval.degradation import *
def go(l,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=f();print(" ",l,"|",m.maximum,{k:(getattr(m,k) if isinstance(getattr(m,k),str) else np.round(np.asarray(getattr(m,k),float),6).tolist()) for k in("transform","beta","sigma","alpha","mu","gamma") if getattr(m,k,None) is not None},"W:",[str(x.message)[:70] for x in w])
        except Exception as e:print(" ",l,"|",type(e).__name__,str(e)[:140])
t=np.repeat([10.,20.,30.,40.],3)
y=50-.5*t
for tr in("linear","best"):
    go("destr exact line Normal "+tr,lambda:DestructiveDegradation.fit(t,y,threshold=20.,distribution=Normal,transform=tr))
go("destr exact 2 times best",lambda:DestructiveDegradation.fit([10.,10,20,20],[45.,45,40,40],threshold=20.,distribution=Normal,transform="best"))
go("destr one time",lambda:DestructiveDegradation.fit([10.]*4,[45.,44,46,41],threshold=20.,distribution=Normal))
go("gamma one increment",lambda:GammaProcess.fit([0.,1.],[0.,2.],[1,1],10.))
go("gamma two",lambda:GammaProcess.fit([0.,1.,2.],[0.,2.,4.1],[1,1,1],10.))
go("gamma noise-free Z",lambda:GammaProcess.fit([0.,1,2,0,1,2],[0.,1,2,0,3,6],[1,1,1,2,2,2],10.,Z=[0.,0,0,1,1,1]))
go("wiener 2 units one increment, Z",lambda:WienerProcess.fit([0.,1,0,1],[0.,1,0,3],[1,1,2,2],10.,Z=[0.,0,1,1]))
go("wiener Z still",lambda:WienerProcess.fit([0.,1,2,0,1,2],[0.,1,2.5,0,0,0],[1,1,1,2,2,2],10.,Z=[0.,0,0,1,1,1]))
go("wiener Z, one moves back to start",lambda:WienerProcess.fit([0.,1,2,0,1,2],[0.,1,2.5,0,1,1],[1,1,1,2,2,2],10.,Z=[0.,0,0,1,1,1]))
go("gamma zeros",lambda:GammaProcess.fit([0.,1,2,3,4],[0.,1,1,2.5,3],[1]*5,10.))
go("gamma zeros at stress",lambda:GammaProcess.fit([0.,1,2,3,0,1,2],[0.,1,2.5,3,0,0,0],[1]*4+[2]*3,10.,Z=[0.]*4+[1.]*3))
go("gamma zeros mid stress",lambda:GammaProcess.fit([0.,1,2,0,1,2,0,1],[0.,1,2.5,0,2,2.5,0,0],[1]*3+[2]*3+[3]*2,10.,Z=[0.]*3+[2.]*3+[1.]*2))
