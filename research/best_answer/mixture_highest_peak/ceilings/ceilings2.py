# mixcert.py with (1) the curvature of the table with its sign, (2) when a ceiling no longer rules out several families, each family
# is tested against its own ceiling only (no all-against-all). Floating point; remainders over a cell from 9 points: a trial.
import sys,time,numpy as np; sys.path.insert(0,"."); np.seterr(all="ignore")
from mixbb2 import best_by_climbs,BMAX,BMIN
from mixcert import sample
PLO,PHI=np.log(BMIN),np.log(BMAX); WLO,WHI=.05,.5; HIGH=.3
def rows(key,y):
    lp,la,ip,ia=key.T; dp=(PHI-PLO)/2.**lp; da=(y[-1]-y[0])/2.**la; p=PLO+(ip+.5)*dp; a=y[0]+(ia+.5)*da; h1,h2=dp[:,None]/2,da[:,None]/2; H={}; Z=0
    for s in (0,-1,1):
        for t in (0,-1,1):
            P=(p+s*dp/2)[:,None]; A=(a+t*da/2)[:,None]; b=np.exp(P); z=b*(y-A); e=np.exp(np.minimum(z,50)); f=np.exp(P+z-e); Z=np.maximum(Z,f)
            l1=(1+z*(1-e))*h1; l2=-b*(1-e)*h2
            H[s,t]=(f*(l1*l1+(z*(1-e)-z*z*e)*h1*h1),f*(l2*l2-b*b*e*h2*h2),f*(l1*l2+(-b*(1-e)+b*z*e)*h1*h2))
            if s==t==0: F0,F1,F2=f,f*l1,f*l2
    A,B,X=H[0,0]; R=0
    for v in H.values(): R=np.maximum(R,np.abs(v[0]-A)+np.abs(v[1]-B)+2*np.abs(v[2]-X))
    A_=(a[:,None]-h2); B_=(a[:,None]+h2); near=np.clip(y,A_,B_)   # at the failure itself if the cell holds its place
    t=y-near; b0,b1=np.exp(p[:,None]-h1),np.exp(p[:,None]+h1); bs=np.clip(np.where(t>0,.80647,-1.27846)/np.where(t==0,1e-300,t),b0,b1); z=bs*t; Z=bs*np.exp(z-np.exp(np.minimum(z,50)))*(1+1e-12)
    small=((b1*da[:,None]<1)&(dp[:,None]<.5)); R=np.where(small,R,np.inf); F0=np.where(small,F0,F0)
    return (F0,F1,F2,A,B,X,.55*R,Z)
def over(*D,k=.5):
    *D,Z=D; u,c1,c2=over_(*D,k=k); u=np.where(np.isfinite(u),u,np.inf); ex=Z-D[0]; plain=~(u<Z); return np.where(plain,Z,u),np.where(plain,k*ex,c1),np.where(plain,(1-k)*ex,c2)
def over_(D0,G1,G2,A,B,X,R,k=.5):   # the most a quadratic can be over the cell [-1, 1]^2, plus the remainder
    G1,G2,X=np.abs(G1),np.abs(G2),np.abs(X)
    def edge(P,Q): t=np.where(Q<0,np.minimum(X/np.maximum(-Q,1e-300),1),1); return P+2*t*X+t*t*Q
    q=np.maximum(0,np.maximum(edge(A,B),edge(B,A)))/2; one=D0+G1+G2+q
    def ax(G,K): s=np.where(K<0,np.minimum(G/np.maximum(-K,1e-300),1),1); return np.maximum(G*s+K*s*s/2,0)
    return np.minimum(one,D0+ax(G1,A+X)+ax(G2,B+X))+R,G1+np.maximum(0,A+2*k*X)/2+k*R,G2+np.maximum(0,B+2*(1-k)*X)/2+(1-k)*R
def slopes(u,y):
    N=len(u); f=[]; S=[]; Q=[]
    for j in (0,2):
        p=u[:,j][:,None]; b=np.exp(p); z=b*(y-u[:,j+1][:,None]); e=np.exp(np.minimum(z,50)); f.append(p+z-e)
        S.append((1+z*(1-e),-b*(1-e))); Q.append((z*(1-e)-z*z*e,-b*(1-e)+b*z*e,-b*b*e))
    w=u[:,4][:,None]; m=np.maximum(f[0],f[1]); f1,f2=np.exp(f[0]-m),np.exp(f[1]-m); g=w*f1+(1-w)*f2; k1,k2=f1/g,f2/g; r1,r2=w*k1,(1-w)*k2; d=k1-k2
    G=np.zeros((N,5)); H=np.zeros((N,5,5)); s=[*S[0],*S[1]]; r=[r1,r1,r2,r2]
    for i in range(4): G[:,i]=(r[i]*s[i]).sum(1)
    G[:,4]=d.sum(1); H[:,4,4]=-(d*d).sum(1)
    for i in range(4):
        H[:,i,4]=H[:,4,i]=(s[i]*((k1 if i<2 else -k2)-r[i]*d)).sum(1)
        for j in range(i,4):
            h=-r[i]*r[j]*s[i]*s[j]
            if (i<2)==(j<2): h=h+r[i]*(s[i]*s[j]+Q[i//2][i%2+j%2])
            H[:,i,j]=H[:,j,i]=h.sum(1)
    return G,H
DES=np.array([[a,b,c,a*b,a*c] for a in (-1,1) for b in (-1,1) for c in (-1,1)]+[[a,b,c,-a*b,-a*c] for a in (-1,1) for b in (-1,1) for c in (-1,1)],float)
def flat(c,h,y):
    """1: no flat point in the box; 2: at most one; 0: not known"""
    G,H=slopes(c,y); sc=h[:,:,None]*h[:,None,:]; G=G*h; H0=H*sc; lo=H0.copy(); hi=H0.copy()
    for e in DES: X=slopes(c+e*h,y)[1]*sc; lo=np.minimum(lo,X); hi=np.maximum(hi,X)
    mid=(lo+hi)/2; rad=.6*(hi-lo)+1e-12; big=np.abs(mid)+rad; out=np.zeros(len(c),int)
    out[(np.abs(G)>big.sum(2)).any(1)]=1
    ok=np.isfinite(H0).all((1,2))&np.isfinite(rad).all((1,2)); Y=np.zeros_like(H0); Y[ok]=np.linalg.pinv(mid[ok]); M=(np.abs(np.eye(5)-Y@mid)+np.abs(Y)@rad).sum(2); d=np.abs(np.einsum('ijk,ik->ij',Y,G))
    out[ok&(out==0)&(M.max(1)<1)]=2; out[ok&(d>1+M).any(1)&(M.max(1)<5)]=1
    # no peak: the likelihood bends upward along one direction, all over the box
    o2=np.where(ok&(out==0))[0]
    if len(o2):
        e,V=np.linalg.eigh(mid[o2]); v=V[:,:,-1]; av=np.abs(v); out[o2[e[:,-1]>np.einsum('ij,ijk,ik->i',av,rad[o2],av)]]=1
    # no flat point: it rises along the turn about a failure, all over the box
    o2=np.where(ok&(out==0))[0]
    if len(o2):
        for j in (0,2):
            A=c[o2,j+1]; near_=np.argsort(np.abs(y-A[:,None]),1)[:,:2]
            for q in (0,1):
                D=np.zeros((len(o2),5)); D[:,j]=1/h[o2,j]; D[:,j+1]=(y[near_[:,q]]-A)/h[o2,j+1]; D/=np.abs(D).max(1,keepdims=True)
                gd=np.abs((G[o2]*D).sum(1)); hd=(np.abs(np.einsum('ijk,ik->ij',mid[o2],D))+np.einsum('ijk,ik->ij',rad[o2],np.abs(D))).sum(1)
                out[o2[gd>hd*(1+1e-9)]]=1
    # what to cut next: what the two tests lose most by
    row=np.argmax(np.abs(G)/big.sum(2),1); cut=np.argmax(big[np.arange(len(c)),row],1); near=ok&(M.max(1)<30); cut[near]=np.argmax((np.abs(Y)@rad).max(1),1)[near]
    wide=np.stack([h[:,0]*2/.5,h[:,1]*2*np.exp(c[:,0]+h[:,0]),h[:,2]*2/.5,h[:,3]*2*np.exp(c[:,2]+h[:,2])],1); big_=wide.max(1)>=1; out[big_]=0; cut[big_]=np.argmax(wide,1)[big_]
    return out,cut
def find(c,y):
    u=c.copy()[None]
    for _ in range(60):
        G,H=slopes(u,y); d=np.linalg.lstsq(H[0],G[0],rcond=None)[0]; u=u-d*min(1,.3/max(np.abs(d).max(),1e-300))
        if not np.isfinite(u).all(): return None
    G,H=slopes(u,y)
    return (u[0],np.linalg.eigvalsh(H[0]).max()<0) if np.abs(G).max()<1e-7 else None
def part(key,y):      # how much of the remainder is the shape's, and not the place's
    b=np.exp(PLO+(key[:,2]+1)*(PHI-PLO)/2.**key[:,0]); R=y[-1]-y[0]; h1=(PHI-PLO)/2.**key[:,0]*(1+b*R/2); h2=R/2.**key[:,1]*b; return h1/(h1+h2)
def may(key,y):
    lp,la,ip,ia=key.T; dp=(PHI-PLO)/2.**lp; da=(y[-1]-y[0])/2.**la; b0,b1=np.exp(PLO+ip*dp),np.exp(PLO+(ip+1)*dp); a0=y[0]+ia*da; a1=a0+da
    g=np.diff(y); near=np.minimum(np.r_[np.inf,g],np.r_[g,np.inf])
    hi=(y-a0[:,None]); hi=np.where(hi>0,hi*b1[:,None],hi*b0[:,None]); lo=(y-a1[:,None]); lo=np.where(lo>0,lo*b0[:,None],lo*b1[:,None])
    return ((hi>=-1.35)&(lo<=.8066)&(b0[:,None]*near<3.7)).any(1)
class Cells:
    def __init__(s,y): s.y=y; s.ix={}; s.key=np.zeros((0,4),int); s.M=[np.zeros((0,len(y)))]*8; s.may=np.zeros(0,bool)
    def get(s,K):
        U,inv=np.unique(K,axis=0,return_inverse=True); new=[i for i,k in enumerate(map(tuple,U.tolist())) if k not in s.ix]
        if new:
            N=len(s.key); [s.ix.__setitem__(tuple(U[i].tolist()),N+j) for j,i in enumerate(new)]; s.key=np.r_[s.key,U[new]]; s.may=np.r_[s.may,may(U[new],s.y)]; R=rows(U[new],s.y); s.M=[np.r_[m,r] for m,r in zip(s.M,R)]
        return np.array([s.ix[k] for k in map(tuple,U.tolist())])[inv.ravel()]
def mixes(fi,fj,w0,w1,n,T):
    w=.5*(w0+w1)
    for _ in range(10):
        g=(1-w)[:,None]*fj+w[:,None]*fi; r=(fi-fj)/g; w=np.clip(w+r.sum(1)/(r*r).sum(1),w0,w1)
        w=np.where(np.isfinite(w),w,.5*(w0+w1))
    g=np.maximum((1-w)[:,None]*fj+w[:,None]*fi,1e-250); L=np.log(g).sum(1); return w,g,L,np.exp(np.minimum((T-L)/n,500))
def prove(x,V,limit=50.,eps=.1,B=48,seed=0,verbose=False,local=None):
    prove.points=[]; prove.flat=[0,0]; rng=np.random.default_rng(seed); n=len(x); ly=np.log(x); y=ly-ly.mean(); T=V+ly.sum()+eps; C=Cells(y); t0=time.time()
    ip,ia=np.meshgrid(np.arange(8),np.arange(8)); c=C.get(np.c_[np.full(64,3),np.full(64,3),ip.ravel(),ia.ravel()])
    i,j=np.meshgrid(c,c); k=3; W=np.linspace(WLO,WHI,k+1); I=np.repeat(i.ravel(),k); J=np.repeat(j.ravel(),k); w0=np.tile(W[:-1],4096); w1=np.tile(W[1:],4096)
    refs=0; tested=len(I); prove.log=[]
    while len(I):
        ok=C.may[I]&C.may[J]; I,J,w0,w1=I[ok],J[ok],w0[ok],w1[ok]
        ok=np.ones(len(I),bool)
        for q in range(0,len(I),20000): k=slice(q,q+20000); ok[k]=~(np.log(np.maximum(w1[k,None]*C.M[7][I[k]]+(1-w0[k,None])*C.M[7][J[k]],1e-300)).sum(1)<=T)
        I,J,w0,w1=I[ok],J[ok],w0[ok],w1[ok]
        if not len(I): break
        fresh=np.ones(len(I),bool); split=np.zeros((len(I),5)); LL=np.zeros(len(I)); many=True
        while many and fresh.any():      # one ceiling against every family that is left
            if time.time()-t0>limit: return None,refs,tested,len(C.key),time.time()-t0,len(I)
            todo=np.where(fresh)[0]; pick=rng.choice(todo,min(B,len(todo)),replace=False); before=len(I)
            w,g,L,t=mixes(C.M[0][I[pick]],C.M[0][J[pick]],w0[pick],w1[pick],n,T); refs+=len(pick); q=1/(n*g)
            used=np.unique(np.r_[I,J]); pos=np.zeros(len(C.key),int); pos[used]=np.arange(len(used)); D=[m[used]@q.T for m in C.M]; U,c1,c2=over(*D,k=part(C.key[used],y)[:,None]); U=U/t
            a,b=pos[I],pos[J]; dead=np.zeros(len(I),bool)
            for m in range(len(pick)):
                l=np.where(~dead)[0]; ui,uj=U[a[l],m],U[b[l],m]; dead[l]=np.maximum((1-w0[l])*uj+w0[l]*ui,(1-w1[l])*uj+w1[l]*ui)<=1
            o=np.arange(len(pick)); a,b=a[pick],b[pick]; LL[pick]=L
            split[pick]=np.stack([w*c1[a,o],w*c2[a,o],(1-w)*c1[b,o],(1-w)*c2[b,o],.5*(w1-w0)[pick]*np.abs(D[0][a,o]-D[0][b,o])],1)
            fresh[pick]=False; keep=~dead; I,J,w0,w1,fresh,split,LL=(v[keep] for v in (I,J,w0,w1,fresh,split,LL)); many=before-len(I)>4*len(pick)
        todo=np.where(fresh)[0]; dead=np.zeros(len(I),bool)
        for s in range(0,len(todo),4000):   # each against its own
            if time.time()-t0>limit: return None,refs,tested,len(C.key),time.time()-t0,len(I)
            k=todo[s:s+4000]; Mi=[m[I[k]] for m in C.M]; Mj=[m[J[k]] for m in C.M]; w,g,L,t=mixes(Mi[0],Mj[0],w0[k],w1[k],n,T); q=1/(n*g); refs+=len(k)
            Di=[np.einsum('ij,ij->i',m,q) for m in Mi]; Dj=[np.einsum('ij,ij->i',m,q) for m in Mj]; ui,a1,a2=over(*Di,k=part(C.key[I[k]],y)); uj,b1,b2=over(*Dj,k=part(C.key[J[k]],y)); LL[k]=L
            dead[k]=np.maximum((1-w0[k])*uj+w0[k]*ui,(1-w1[k])*uj+w1[k]*ui)<=t
            split[k]=np.stack([w*a1,w*a2,(1-w)*b1,(1-w)*b2,.5*(w1[k]-w0[k])*np.abs(Di[0]-Dj[0])],1)
        keep=~dead; I,J,w0,w1,split,LL=(v[keep] for v in (I,J,w0,w1,split,LL))
        if len(C.key)>600 and len(I):
            def box(K): lp,la,ip,ia=K.T; dp=(PHI-PLO)/2.**lp; da=(y[-1]-y[0])/2.**la; return PLO+(ip+.5)*dp,y[0]+(ia+.5)*da,dp/2,da/2
            p1,a1,h1,k1=box(C.key[I]); p2,a2,h2,k2=box(C.key[J]); c=np.stack([p1,a1,p2,a2,(w0+w1)/2],1); h=np.stack([h1,k1,h2,k2,(w1-w0)/2],1); res=np.zeros(len(I),int); cut=np.zeros(len(I),int)
            for s in range(0,len(I),4000):
                if time.time()-t0>limit: return None,refs,tested,len(C.key),time.time()-t0,len(I)
                res[s:s+4000],cut[s:s+4000]=flat(c[s:s+4000],h[s:s+4000],y)
            for i in np.where(res==2)[0]:
                v=find(c[i],y)
                if v is not None and (np.abs(v[0]-c[i])<=h[i]*1.0001).all() and not any(np.abs(v[0]-q[0]).max()<1e-5 for q in prove.points): prove.points.append(v)
            prove.flat[0]+=(res==1).sum(); prove.flat[1]+=(res==2).sum(); keep=res==0; I,J,w0,w1,split,LL,cut=(v[keep] for v in (I,J,w0,w1,split,LL,cut)); high=np.where(LL>T-HIGH)[0]; split[high]=0; split[high,cut[high]]=1e-9
        if not len(I): break
        short=T-eps-np.nan_to_num(LL,nan=-1e9); prove.log.append((len(I),np.quantile(short,[0,.25,.5,.75,1]).round(2)))
        if verbose: print("  left",len(I),"cells",len(C.key),"ceilings",refs,"time",round(time.time()-t0,1),"short of the best by",prove.log[-1][1],flush=True)
        KI,KJ=C.key[I],C.key[J]; R=y[-1]-y[0]; lost=~(split.max(1)<50)      # the ceiling says nothing here: cut what is widest for the plain bound
        if lost.any():
            for K,o in ((KI,0),(KJ,2)):
                b=np.exp(PLO+(K[:,2]+1)*(PHI-PLO)/2.**K[:,0]); h1=(PHI-PLO)/2.**K[:,0]/2; h2=R/2.**K[:,1]/2; split[lost,o]=(h1*(1+b*R/2))[lost]; split[lost,o+1]=(h2*b)[lost]
            split[lost,4]=0
        which=np.argmax(split,1); parts=[]
        for half in (0,1):
            a,b,u,v=KI.copy(),KJ.copy(),w0.copy(),w1.copy()
            for K,o in ((a,0),(b,2)):
                for d in (0,1): m=which==o+d; K[m,d]+=1; K[m,2+d]=2*K[m,2+d]+half
            m=which==4; mid=.5*(u+v); (v if half==0 else u)[m]=mid[m]; parts.append((a,b,u,v))
        KI=np.r_[parts[0][0],parts[1][0]]; KJ=np.r_[parts[0][1],parts[1][1]]; w0=np.r_[parts[0][2],parts[1][2]]; w1=np.r_[parts[0][3],parts[1][3]]
        I,J=C.get(KI),C.get(KJ); tested+=len(I)
        if len(C.key)*n*56>1.5e9: return None,refs,tested,len(C.key),time.time()-t0,len(I)
    return True,refs,tested,len(C.key),time.time()-t0,0
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[1]))
    for n in map(int,sys.argv[2].split(",")):
        x=sample(rng,n); got=best_by_climbs(x)
        if got is None: print(n,"no sensible peak"); continue
        V,i,w_,a_,b_=got; r=prove(x,V,float(sys.argv[3]),eps=-float(sys.argv[4]),verbose=len(sys.argv)>5)
        print(n,"shapes",b_[i].round(1),"share",w_[i].round(2),"| settled:",r[0],"ceilings",r[1],"pairs",r[2],"cells",r[3],"time",round(r[4],1),"left",r[5],"flat points found",[(q[0].round(2).tolist(),"peak" if q[1] else "pass") for q in prove.points],prove.flat,flush=True)
