"""_NestedGradient beside a 30-digit integral of my own, over histories with late entry, windows, ties, clusters of one item."""
import sys, warnings, numpy as np, mpmath as mp
warnings.simplefilter("ignore")
from surpyval.recurrent import HPP, CoxLewis, CrowAMSAA, Duane
from surpyval.recurrent.shared_frailty import _Layout
from surpyval.recurrent.nested_frailty import _NestedGradient,_NestedLikelihood
import surpyval.recurrent.nested_frailty as nf
from surpyval.utils.recurrent_utils import handle_xicn
sys.argv=[sys.argv[0]]+sys.argv[1:]
src=open('nf/cause.py').read(); exec(src[src.index("mp.mp.dps"):src.index("def nll")]); exec(src[src.index("P={"):src.index("def data")])
mp.mp.dps=30
def data(r,kind):
    n=int(r.integers(4,9)); z=r.normal(size=(n,1)).round(1); x=[];i=[];c=[];Z=[];tl=[];W={}; hist=[]
    for k in range(n):
        s=0. if 'late' not in kind else float(r.uniform(0,8)); end=s+r.uniform(5,40)
        wins=[(s,end)]
        if 'win' in kind: a,b=np.sort(r.uniform(s+.5,end,2)); wins=[(s,float(a)),(float(b),end)]
        ev=[]
        for a,b in wins:
            m=int(r.integers(0,5 if 'many' not in kind else 40)) if k else 0
            t=np.sort(r.uniform(a+.01,b,m)); 
            if 'ties' in kind and len(t)>1: t[1]=t[0]; t=np.sort(t)
            ev+=list(t)
        hist.append((wins,ev,z[k]))
        for v in ev: x.append(v);i.append(k);c.append(0);Z.append(z[k]);tl.append(s)
        if 'win' in kind: W[k]=wins
        else: x.append(end);i.append(k);c.append(1);Z.append(z[k]);tl.append(s)
    kw=dict(x=np.array(x),i=i,c=c,Z=np.array(Z))
    if W: kw=dict(x=np.array(x),i=i,c=c,windows=W); hist=[(w,e,np.zeros(1)) for w,e,_ in hist]
    elif 'late' in kind: kw['tl']=np.array(tl)
    return kw,hist
def nll(d,at,hist,cl):
    b=at[:-3]; tc,ti,g=at[-3:]; ll=M(0); G={}
    for (w,ev,z),k in zip(hist,cl):
        A=sum(cif(d,b,M(q))-cif(d,b,M(p)) for p,q in w)*mp.exp(M(float(z[0]))*g)
        for v in ev: ll+=lii(d,b,M(float(v)))+M(float(z[0]))*g
        ll+=sum(mp.log1p(j*ti) for j in range(len(ev))); G.setdefault(k,[]).append((len(ev),A))
    for its in G.values():
        N=sum(n for n,_ in its)
        def h(w):
            v=mp.exp(w); s=N*w
            for n,A in its: s-= n*A*v if False else (A*v if ti==0 else (n+1/ti)*mp.log1p(ti*A*v))
            return s
        if tc==0: ll+=h(M(0)); continue
        k=1/tc; f=lambda w: h(w)+k*(w-mp.expm1(w)) # gamma density in w relative to e^-k
        # peak, with e^w-1 to keep digits
        lo,hi=M(-80),M(80)
        dh=lambda w: N-sum((A*mp.exp(w) if ti==0 else (n+1/ti)*ti*A*mp.exp(w)/(1+ti*A*mp.exp(w))) for n,A in its)-k*mp.expm1(w)
        for _ in range(110):
            m=(lo+hi)/2
            if dh(m)>0: lo=m
            else: hi=m
        m=lo; sd=1/mp.sqrt(k*mp.exp(m)+sum((A*mp.exp(m) if ti==0 else (n*ti+1)*A*mp.exp(m)/(1+ti*A*mp.exp(m))**2) for n,A in its))
        top=f(m); 
        # steps out until 1e-34 is reached
        L=m; 
        while f(L)-top>-80: L-=2*sd
        R=m
        while f(R)-top>-80: R+=2*sd
        if tc<2:
            K=260; st=(R-L)/K; I=mp.fsum(mp.exp(f(L+q*st)-top) for q in range(K+1))*st
        else:
            st=M(1)/ST; I=M(0)   # w = m + s - e^-s: a long tail to the left
            for q in range(-14*ST,25*ST):
                u=q*st; I+=mp.exp(f(m+u-mp.exp(-u))-top)*(1+mp.exp(-u))
            I*=st
        ll+=mp.log(I)+top+k*mp.log(k)-k-mp.loggamma(k)
    return -ll
def slope(d,at,hist,cl):
    at=[M(float(v)) for v in at]; out=[]
    for j in range(len(at)):
        h=max(abs(at[j]),M(10)**-2)*M(10)**-7 if j not in (len(at)-3,len(at)-2) else at[j]*M(10)**-7
        if h==0:
            f=[]; h=M(10)**-6
            for m in range(3):
                a=list(at);a[j]=m*h;f.append(nll(d,a,hist,cl))
            out.append((-3*f[0]+4*f[1]-f[2])/(2*h)); continue
        a=list(at);b=list(at);a[j]+=h;b[j]-=h
        out.append((nll(d,a,hist,cl)-nll(d,b,hist,cl))/(2*h))
    return np.array([float(v) for v in out])
r=np.random.default_rng(9200); W={}; ST=int(sys.argv[2])
V=[(5.,.2),(40.,30.),(1000.,1000.)]
for rep in range(int(sys.argv[1])):
    kind=['plain','late','win','late+win','late+ties','many'][rep%6]
    kw,hist=data(r,kind); d=[CrowAMSAA,Duane,CoxLewis,HPP][int(r.integers(4))]
    D=handle_xicn(as_recurrent_data=True,**kw); L=_Layout(D,None,'gamma')
    cl=np.r_[0,1,r.integers(0,3,len(hist)-2)]
    # layout's items in its own order
    order=L.labels if hasattr(L,'labels') else list(range(len(hist)))
    cof=np.array([cl[int(k)] for k in order]); nz=L.Z.shape[1]; cof=np.unique(cof,return_inverse=True)[1]
    lik=_NestedLikelihood(d,L,L.Z,cof); assert L.n_events.astype(int).tolist()==[len(hist[int(k)][1]) for k in order]
    b=P[d](r); g=r.normal()*.5
    for tc,ti in V:
        at=np.r_[b,tc,ti,g]; q0=at if nz else at[:-1]; a=_NestedGradient(lik)(q0); a=a if nz else np.r_[a,0.]; t=slope(d,at,hist,cl); e=abs(a-t)/np.maximum(abs(t),1e-2)
        val=abs(float(lik(q0))-float(nll(d,[M(float(q)) for q in at],hist,cl)))
        w=W.setdefault((tc,ti),[0,0,0,0]); w[0]=max(w[0],e[:-3].max(),e[-1]); w[1]=max(w[1],e[-3]); w[2]=max(w[2],e[-2]); w[3]=max(w[3],val)
        if e.max()>1e-4: print(kind,d.name if hasattr(d,'name') else d,tc,ti,a,t,flush=True)
for k,w in W.items(): print(k,"rest %.1e theta_cluster %.1e theta_item %.1e | value %.1e"%tuple(w))
