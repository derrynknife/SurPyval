"""How long the boxes take under each rule. fast.py BOXES SETS... (hr.so built from hr.cpp)"""
import ctypes,sys,time; sys.path.insert(0,"../search")
import numpy as np, breakA as K, runhp as H, rules as U
L=ctypes.CDLL("./hr.so"); L.hp.restype=ctypes.c_long
def prove(y,top,wm,bmax,maxn):
    d=np.array([np.log(2.0872/np.ptp(y)),min(np.log(3.7/np.min(np.diff(y))),np.log(bmax)),wm]); o=np.zeros(12); t=time.time(); s=L.hp(H.ptr(y),len(y),ctypes.c_double(top),H.ptr(d),ctypes.c_long(int(maxn)),H.ptr(o)); return s,time.time()-t,o
if __name__=="__main__":
    S=H.sets()
    for nm in sys.argv[2:]:
        y=np.unique(np.log(np.round(S[nm],2))); N=len(y); A=U.allpeaks(y)
        for name,r0,b0 in (("Nw>=3",3.,1e9),("b<=20",0.,20.),("Nw>=3,b<=50",3.,50.)):
            if 2*r0>N: continue
            B=[v for v,p in A if N*min(q[2] for q in U.desc(p))>=r0 and max(q[1] for q in U.desc(p))<=b0]
            V=B[0] if B else -1e9; s,t,o=prove(y,V+.1,max(r0/N,0),b0,float(sys.argv[1])); print(nm,name,"peak",round(V,3) if B else "none known: value -inf","DONE" if s>0 else "NOT","boxes",abs(s),round(t,1),"s",o[:5].astype(int),"" if s>0 else np.round(o[5:10],3),flush=True)
