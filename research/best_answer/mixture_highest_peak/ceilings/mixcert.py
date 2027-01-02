# One ceiling rules out a whole family of mixtures at once. For any h > 0: sum log(g/h) <= n log mean(g/h), and for a mix g the mean is
# the same mix of D(part) = mean(part/h): a table over ONE part (2 unknowns) bounds EVERY pair (and every three, four ...).
# Floating point, and the bound of the curvature over a cell is from 9 points: a trial, no proof.
import sys,time,numpy as np; sys.path.insert(0,"."); np.seterr(all="ignore")
from mixbb2 import best_by_climbs,BMAX,BMIN
PLO,PHI=np.log(BMIN),np.log(BMAX); WLO,WHI=.05,.5
def rows(key,y):
    lp,la,ip,ia=key.T; dp=(PHI-PLO)/2.**lp; da=(y[-1]-y[0])/2.**la; p=PLO+(ip+.5)*dp; a=y[0]+(ia+.5)*da; C=0
    for s in (-1,0,1):
        for t in (-1,0,1):
            P=(p+s*dp/2)[:,None]; A=(a+t*da/2)[:,None]; b=np.exp(P); z=b*(y-A); e=np.exp(np.minimum(z,50)); f=np.exp(P+z-e)
            l1=1+z*(1-e); l2=-b*(1-e); h1,h2=dp[:,None]/2,da[:,None]/2
            q=f*((l1*h1+l2*h2)**2+(z*(1-e)-z*z*e)*h1*h1-b*b*e*h2*h2); q2=f*((l1*h1-l2*h2)**2+(z*(1-e)-z*z*e)*h1*h1-b*b*e*h2*h2)
            x=2*f*(-b*(1-e)+b*z*e)*h1*h2; C=np.maximum(C,np.maximum(q+x,q2-x))
            if s==t==0: F0,F1,F2=f,f*l1*h1,f*l2*h2
    return [v.astype(np.float32) if 0 else v for v in (F0,F1,F2,.55*C)]
class Cells:
    def __init__(s,y): s.y=y; s.ix={}; s.key=np.zeros((0,4),int); s.M=[np.zeros((0,len(y)))]*4
    def get(s,K):
        U,inv=np.unique(K,axis=0,return_inverse=True); new=[i for i,k in enumerate(map(tuple,U)) if k not in s.ix]
        if new:
            N=len(s.key); [s.ix.__setitem__(tuple(U[i]),N+j) for j,i in enumerate(new)]; s.key=np.r_[s.key,U[new]]; R=rows(U[new],s.y); s.M=[np.r_[m,r] for m,r in zip(s.M,R)]
        return np.array([s.ix[tuple(u)] for u in U])[inv.ravel()]
def prove(x,V,limit=50.,eps=.1,B=48,seed=0,verbose=False):
    rng=np.random.default_rng(seed); n=len(x); ly=np.log(x); y=ly-ly.mean(); T=V+ly.sum()+eps; C=Cells(y); t0=time.time()
    ip,ia=np.meshgrid(np.arange(8),np.arange(8)); base=np.c_[np.full(64,3),np.full(64,3),ip.ravel(),ia.ravel()]; c=C.get(base)
    i,j=np.meshgrid(c,c); k=3; W=np.linspace(WLO,WHI,k+1); I=np.repeat(i.ravel(),k); J=np.repeat(j.ravel(),k); w0=np.tile(W[:-1],64*64); w1=np.tile(W[1:],64*64)
    fresh=np.ones(len(I),bool); refs=0; tested=len(I); out=None
    while len(I):
        if time.time()-t0>limit or len(I)>4_000_000: return None,refs,tested,len(C.key),time.time()-t0,len(I)
        todo=np.where(fresh)[0]
        pick=rng.choice(todo,min(B,len(todo)),replace=False) if len(todo) else None
        if pick is None or len(todo)==0:   # every one left was not ruled out by its own ceiling: cut each in two, across what costs most
            s=split; KI,KJ=C.key[I],C.key[J]; which=np.argmax(s,1); parts=[]
            for half in (0,1):
                a,b,u,v=KI.copy(),KJ.copy(),w0.copy(),w1.copy()
                for K,o in ((a,0),(b,2)):
                    for d in (0,1): m=which==o+d; K[m,d]+=1; K[m,2+d]=2*K[m,2+d]+half
                m=which==4; mid=.5*(u+v); (v if half==0 else u)[m]=mid[m]; parts.append((a,b,u,v))
            KI=np.r_[parts[0][0],parts[1][0]]; KJ=np.r_[parts[0][1],parts[1][1]]; w0=np.r_[parts[0][2],parts[1][2]]; w1=np.r_[parts[0][3],parts[1][3]]
            I,J=C.get(KI),C.get(KJ); fresh=np.ones(len(I),bool); tested+=len(I); del split
            if verbose: print("  split:",len(I),"left, cells",len(C.key),"ceilings",refs,"time",round(time.time()-t0,1),flush=True)
            continue
        fi,fj=C.M[0][I[pick]],C.M[0][J[pick]]; w=.5*(w0[pick]+w1[pick])
        for _ in range(12):
            g=(1-w)[:,None]*fj+w[:,None]*fi; r=(fi-fj)/g; w=np.clip(w+r.sum(1)/(r*r).sum(1),w0[pick],w1[pick])
        g=(1-w)[:,None]*fj+w[:,None]*fi; g=np.maximum(g,1e-250); q=1/(n*g); t=np.exp(np.minimum((T-np.log(g).sum(1))/n,500)); refs+=len(pick)
        used=np.unique(np.r_[I,J]); pos=np.zeros(len(C.key),int); pos[used]=np.arange(len(used))
        D=[m[used]@q.T for m in C.M]; U=(D[0]+np.abs(D[1])+np.abs(D[2])+D[3])/t
        a,b=pos[I],pos[J]; dead=np.zeros(len(I),bool)
        for m in range(len(pick)):
            l=np.where(~dead)[0]; ui,uj=U[a[l],m],U[b[l],m]; dead[l]=np.maximum((1-w0[l])*uj+w0[l]*ui,(1-w1[l])*uj+w1[l]*ui)<=1
        # the cost of each side, for those whose own ceiling did not do it
        if 'split' not in locals(): split=np.zeros((len(I),5))
        o=np.arange(len(pick)); a,b=a[pick],b[pick]; wm=w
        split[pick]=np.stack([wm*(np.abs(D[1][a,o])+.5*D[3][a,o]),wm*(np.abs(D[2][a,o])+.5*D[3][a,o]),(1-wm)*(np.abs(D[1][b,o])+.5*D[3][b,o]),(1-wm)*(np.abs(D[2][b,o])+.5*D[3][b,o]),.5*(w1-w0)[pick]*np.abs(D[0][a,o]-D[0][b,o])],1)
        fresh[pick]=False; keep=~dead; I,J,w0,w1,fresh,split=I[keep],J[keep],w0[keep],w1[keep],fresh[keep],split[keep]
    return True,refs,tested,len(C.key),time.time()-t0,0
def sample(rng,n):
    w=rng.uniform(.25,.75); A=[1,10**rng.uniform(.3,1.2)]; B=rng.uniform(.9,4,2)
    return np.sort(np.where(rng.random(n)<w,A[0]*rng.weibull(B[0],n),A[1]*rng.weibull(B[1],n)))
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[1]))
    for n in map(int,sys.argv[2].split(",")):
        x=sample(rng,n); got=best_by_climbs(x)
        if got is None: print(n,"no sensible peak"); continue
        V,i,w_,a_,b_=got; r=prove(x,V,float(sys.argv[3]),verbose=len(sys.argv)>4)
        print(n,"shapes",b_[i].round(1),"share",w_[i].round(2),"| none higher by 0.1:",r[0],"ceilings",r[1],"pairs",r[2],"cells",r[3],"time",round(r[4],1),"left",r[5],flush=True)
