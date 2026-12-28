import numpy as np
inf=np.inf
O,I=(0.,0.),(0.,1.)
def pt(a,b): return (1/(b-a),-a/(b-a))
class Rows:
    def __init__(s,R):
        s.s,s.e,s.tl,s.tr,s.w,s.x=R
        s.loF,s.hiF=np.isfinite(s.tl),np.isfinite(s.tr)
        x=s.x; al=min(np.min(s.s[x],initial=inf),np.min(s.e[~x],initial=inf)); be=max(np.max(s.s[x],initial=-inf),np.max(s.s[~x],initial=-inf))
        s.al,s.be=al,be
        f=np.concatenate([v[np.isfinite(v)] for v in R[:4]]); s.A0,s.B0=f.min(),f.max(); s.f=np.unique(f)
def span(s,e,U,V,grad=False):
    """min(1,Ue+V)-max(0,Us+V), for points (m,) x rows (n,)"""
    U=U[:,None];V=V[:,None]
    with np.errstate(invalid="ignore"):
        up=np.where(np.isfinite(e),U*np.where(np.isfinite(e),e,0)+V,inf); lo=np.where(np.isfinite(s),U*np.where(np.isfinite(s),s,0)+V,-inf)
    cu,cl=up<1,lo>0
    N=np.where(cu,up,1.)-np.where(cl,lo,0.)
    if not grad: return N
    e0,s0=np.where(np.isfinite(e),e,0),np.where(np.isfinite(s),s,0)
    return N,np.where(cu,e0,0.)-np.where(cl,s0,0.),1.*cu-cl
def values(R,U,V):
    with np.errstate(all="ignore"):
        N=np.where(R.x,U[:,None],span(R.s,R.e,U,V)); D=span(R.tl,R.tr,U,V)
        v=np.sum(R.w*(np.log(N)-np.log(D)),1)
    ok=np.all(N>0,1)&np.all(D>0,1)
    return np.where(ok&~np.isnan(v),v,-inf)
def part(R,g,tri,c,use):
    """ceiling of the rows g on triangles (m,3,2) with centre c (m,2), over the vertices ``use`` (m,3)"""
    if not g.any(): return np.zeros(len(tri))
    s,e,tl,tr,w,x=(v[g] for v in (R.s,R.e,R.tl,R.tr,R.w,R.x))
    with np.errstate(all="ignore"):
        N,nu,nv=span(s,e,c[:,0],c[:,1],True)
        N0,nu0,nv0=N,nu,nv; N=np.where(x,c[:,:1],N); nu=np.where(x,1.,nu); nv=np.where(x,0.,nv)
        val=np.empty((3,)+N.shape)
        for j in range(3):
            P=tri[:,j]; D=span(tl,tr,P[:,0],P[:,1])
            one=np.log(N)+nu/N*(P[:,0]-c[:,0])[:,None]+nv/N*(P[:,1]-c[:,1])[:,None]-np.log(np.maximum(D,0))
            one=np.where(np.isnan(one),inf,one); val[j]=np.where(use[:,j][:,None],one,-inf)
        top=val.max(0); cap=(top>0)&~x          # such a row is taken as 0
        val=np.where(cap[None],0.,val)
        out=np.max(np.sum(w*val,2),0)
    return out
def ceilings(R,tri,zone):
    m=len(tri); hasO=np.all(tri==0,2); hasI=(tri[:,:,0]==0)&(tri[:,:,1]==1)
    c=tri.mean(1); allv=np.ones((m,3),bool); out=np.zeros(m)
    both=R.loF&R.hiF; hi=R.hiF&~R.loF; lo=R.loF&~R.hiF; no=~R.loF&~R.hiF
    z0=zone==0
    # both finite: constant in zone 0
    if z0.any():
        with np.errstate(divide="ignore"):
            k=np.sum(R.w[both]*(np.log(np.where(R.x[both],1.,R.e[both]-R.s[both]))-np.log(R.tr[both]-R.tl[both])))
        out[z0]+=k
    def add(g,idx,corner):
        if not len(idx) or not g.any(): return
        t=tri[idx]; k=corner[idx]; any_=k.any(1); use=~k
        cc=c[idx].copy()
        if any_.any(): cc[any_]=(t*use[:,:,None]).sum(1)[any_]/2
        out[idx]+=part(R,g,t,cc,use)
    i0,i1,i2,i3=(np.flatnonzero(zone==z) for z in range(4)); none=np.zeros((m,3),bool)
    add(no,np.arange(m),none)
    for z,i in enumerate((i0,i1,i2,i3)):
        co=hasO if z in(0,1) else none; ci=hasI if z in(0,2) else none
        add(hi,i,co); add(lo,i,ci)
        if z==1: add(both,i,co)
        if z==2: add(both,i,ci)
        if z==3: add(both,i,none)
    return out
def start(R):
    al,be,A0,B0=R.al,R.be,R.A0,R.B0
    P0=pt(A0,B0); T=[];Z=[]
    T.append((O,I,P0));Z.append(0)
    cap=None
    if al>be: return None
    if al>A0: T.append((O,P0,pt(al,B0)) if B0>al else None);Z.append(1)
    if be<B0: T.append((I,P0,pt(A0,be)) if be>A0 else None);Z.append(2)
    if al<be:
        P1,P,P2=pt(al,B0),pt(al,be),pt(A0,be)
        if al>A0: T.append((P0,P1,P));Z.append(3)
        if be<B0: T.append((P0,P,P2));Z.append(3)
    else:
        gap=np.min(np.abs(R.f[R.f!=al])); d=np.min(np.abs(R.f[R.f!=al]-al)); cap=1/d
        Q=[P0]+([pt(al,B0)] if B0>al else [])+([(cap,-al*cap)] )+[(cap,1-al*cap)]+([pt(A0,al)] if A0<al else [])
        for j in range(1,len(Q)-1): T.append((Q[0],Q[j],Q[j+1]));Z.append(3)
    keep=[(t,z) for t,z in zip(T,Z) if t is not None]
    return np.array([t for t,_ in keep],float),np.array([z for _,z in keep]),cap
def solve(R,tol=1e-7,limit=200000):
    st=start(R)
    if st is None: return None
    tri,zone,cap=st; best=-inf; at=None; seen=0; done=[]
    size=None
    while len(tri):
        c=tri.mean(1); v=values(R,c[:,0],c[:,1]); j=int(np.argmax(v)); seen+=len(tri)
        if v[j]>best: best,at=v[j],c[j]
        up=ceilings(R,tri,zone); keep=up>best+tol
        tri,zone,up=tri[keep],zone[keep],up[keep]
        if seen>limit: return best,at,seen,(tri,zone,up),cap
        # split in 4? bisect the longest edge, in units where the triangle's legs are scaled
        if not len(tri): break
        sc=np.array([1/max(np.max(tri[:,:,0]),1e-300),1.])
        # (length on the scale of the law: u relative)
        d=np.stack([tri[:,1]-tri[:,2],tri[:,2]-tri[:,0],tri[:,0]-tri[:,1]],1)
        m0=(R.A0+R.B0)/2; W=(R.B0-R.A0) or 1
        L=(d[:,:,0]*W)**2+(d[:,:,1]+m0*d[:,:,0])**2
        # at a corner: by angle or by reach
        ang=np.arctan2(1.,0)
        for corner in (0.,1.):
            isC=(tri[:,:,0]==0)&(tri[:,:,1]==corner)
            for q in np.flatnonzero(isC.any(1)):
                h=int(np.argmax(isC[q])); g1,g2=(h+1)%3,(h+2)%3
                th=[np.arctan2(W*tri[q,g,0],(corner-tri[q,g,1])*(1 if corner else -1)*(-1 if corner else 1) - m0*tri[q,g,0]*(1 if corner==0 else -1)*(-1 if corner==0 else -1) ) for g in (g1,g2)]
                reach=max(np.hypot(W*tri[q,g,0],tri[q,g,1]-corner+m0*tri[q,g,0]) for g in (g1,g2))
                L[q]=0; 
                if abs(th[0]-th[1])>=reach: L[q,h]=1
                else: L[q,g1]=1 if np.hypot(*(tri[q,g2]-tri[q,h])*[W,1])>=np.hypot(*(tri[q,g1]-tri[q,h])*[W,1]) else 0; L[q,g2]=1-L[q,g1] if abs(th[0]-th[1])<reach else 0
        k=np.argmax(L,1); i=np.arange(len(tri)); p,q,r_=tri[i,k],tri[i,(k+1)%3],tri[i,(k+2)%3]; mid=(q+r_)/2
        tri=np.concatenate([np.stack([p,q,mid],1),np.stack([p,mid,r_],1)]); zone=np.concatenate([zone,zone])
    return best,at,seen,None,cap
