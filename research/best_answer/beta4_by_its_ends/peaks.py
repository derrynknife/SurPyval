import sys;sys.path.insert(0,sys.path[0])
from ends import *
def refine(x,da,db,it=60):
    """Newton in the logs of the distances of the ends"""
    lo,hi=x.min(),x.max(); p=np.log([da,db])
    def g(p):
        d1,d2=np.exp(p); r=surface(x,np.array([lo-d1]),np.array([hi+d2]))
        return r[0][0]*x.size, np.array([-d1*r[1][0],d2*r[2][0]])*x.size,(r[3][0],r[4][0])
    f,gr,sh=g(p)
    for k in range(it):
        h=1e-5; H=np.array([(g(p+h*e)[1]-g(p-h*e)[1])/(2*h) for e in np.eye(2)]);H=(H+H.T)/2
        w,V=np.linalg.eigh(H); w=np.where(w<0,w,-np.abs(w)-1e-8); st=-V@((V.T@gr)/w)
        st*=min(1,1/np.max(np.abs(st)))
        s=1
        while s>1e-9:
            f2,g2,sh2=g(p+s*st)
            if f2>=f-1e-12*abs(f): break
            s/=2
        p=p+s*st;f,gr,sh=f2,g2,sh2
        if np.max(np.abs(gr))<1e-8: break
        if np.max(p-np.log(hi-lo))>12: return None
    return lo-np.exp(p[0]),hi+np.exp(p[1]),f,sh,np.max(np.abs(gr)),np.linalg.eigvalsh(H).max()
def peaks(x,k=40):
    a,b,d=grid(x,k);r=surface(x,a,b);L=r[0]
    Lp=np.pad(L,1,constant_values=-np.inf)
    M=np.max([np.roll(np.roll(Lp,i,0),j,1)[1:-1,1:-1] for i in(-1,0,1) for j in(-1,0,1) if (i,j)!=(0,0)],0)
    I=np.argwhere((L>M)); out=[]
    for i,j in I:
        if i in(0,k-1) or j in(0,k-1): continue
        q=refine(x,d[i],d[j])
        if q and q[5]<0 and q[4]<1e-5 and not any(abs(q[2]-o[2])<1e-6 for o in out): out.append(q)
    lim=[L[-1,:].max()*x.size,L[:,-1].max()*x.size]
    return out,max(lim)
if __name__=="__main__":
    import time,collections
    for al,be in((2.5,3.5),(3,4),(1.5,1.5),(5,5),(2,6),(1.2,3)):
        for n in(20,60,200,1000):
            rng=np.random.default_rng([7,n,int(10*al),int(10*be)]);C=collections.Counter();t=time.perf_counter();beat=0;R=60 if n<1000 else 30
            mn=9
            for _ in range(R):
                x=np.sort(rng.beta(al,be,n));o,l=peaks(x);C[len(o)]+=1
                if o: mn=min(mn,min(min(q[3]) for q in o)); beat+=max(q[2] for q in o)>l
            print((al,be),n,dict(C),"above every limit",beat,"of",R,"min shape %.3f"%mn,"%.3fs each"%((time.perf_counter()-t)/R),flush=True)
