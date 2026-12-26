# each bound by itself against members inside its region
import sys,time,numpy as np,warnings; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.recurrent.parametric import _inflection_cover as I,_shape_cover as S
from surpyval.recurrent.software import _gap_cover as G
which=sys.argv[1]; rng=np.random.default_rng(20261229); t0=time.time(); st={}
def note(n,d):
    d=d[~np.isnan(d)]; a=st.setdefault(n,[0,0,-np.inf]); a[0]+=d.size; a[1]+=int((d>1e-9).sum()); a[2]=max(a[2],d.max(initial=-np.inf))
def watch(r,late=False):
    J=r.integers(1,4); s=np.where(r.random(J)<(.2 if late else .7),0,r.uniform(0,.5,J)); e=s+r.uniform(.1,1-s); m=e.max(); s,e=s/m,e/m
    x,l,h,c=[],[],[],[]
    for a,b in zip(s,e):
        x+=list(r.uniform(a+1e-3*(b-a),b,r.integers(0,5)))
        if r.random()<.7:
            u=np.sort(r.uniform(a,b,2)); 
            if r.random()<.4:u[0]=a
            if r.random()<.3:u[1]=b
            l.append(u[0]);h.append(u[1]);c.append(float(r.integers(1,9)))
    if not x and not c: return watch(r,late)
    f=lambda v:np.array(v,float)
    return S.Watch(f(x),f(l),f(h),f(c),s,e,r.integers(1,4,J).astype(float),1.),s,e
W=lambda k:rng.dirichlet([.5]*3,k)
while time.time()-t0<50:
    w,s,e=watch(rng,rng.random()<.5)
    if which=="cells":
        first=float(w.start.min())
        for ch,z in ((I.Late,0.),(I.Early,first)):
            of=I.Likely(ch,w,z); c0=np.stack([10.**rng.uniform(-3,1.7,60),rng.uniform(0,40,60) if ch is I.Late else 10.**rng.uniform(-3,2,60)],1)
            c=np.abs(c0[:,None]*(1+10.**rng.uniform(-3,.3,60)[:,None,None]*rng.normal(size=(60,3,2))))
            if ch is I.Early and first>0: c[...,1]=np.minimum(c[...,1],.999*np.sqrt(c[...,0])/np.tanh(np.sqrt(c[...,0])*first))
            c[rng.random(60)<.1,0,0]=0.
            top=of.ceilings(c)[0]
            for q in W(8): note(ch.__name__+" ceiling",of.value(np.einsum('j,ijk->ik',q,c))-top)
        n=int(rng.integers(2,9)); t=rng.exponential(size=n)*np.linspace(1,rng.uniform(.2,5),n); g=np.append(0,np.sort(rng.random(n-1)));g=np.append(g,1.)
        p=G.GapPlane(t,0. if rng.random()<.5 else rng.exponential(),g); c=rng.dirichlet([.5]*3,(200,3)); k=rng.random(200)<.5; c[k]=c[k,:1]+.05*(c[k]-c[k,:1])
        top=p.ceilings(c)[0]
        for q in W(8): note("gaps ceiling",p.value(np.einsum('j,ijk->ik',q,c))-top)
        cut=10.**rng.uniform(-4,-.7); y=rng.dirichlet([1,1],200)*cut*rng.random((200,1)); note("gaps corner",p.value(np.column_stack([y[:,0],1-y.sum(1),y[:,1]]))-p.corner(cut))
        f=p.falls(c); q=W(1)[0]; z=np.einsum('j,ijk->ik',q,c)[f]
        if len(z): b=z[:,:2].sum(1); foot=np.column_stack([z[:,0]/b,z[:,1]/b,0*b]); note("gaps falls",p.value(z)-p.value(foot))
        if p.open_end:
            f=p.falls_to_end(c); z=np.einsum('j,ijk->ik',q,c)[f]
            if len(z): b=z[:,0]+z[:,2]; note("gaps falls to end",p.value(z)-p.value(np.column_stack([z[:,0]/b,0*b,z[:,2]/b])))
    else:
        first=float(w.start.min()); early=I.Likely(I.Early,w,first); late=I.Likely(I.Late,w,0.)
        # own stretches as the events were made
        ow=[(a,a,1.,True) for a in w.x]+[(a,b,c,False) for a,b,c in zip(w.low,w.high,w.counts)]; par=[next(j for j in range(len(s)) if s[j]<=a and b<=e[j]) for a,b,_,_ in ow]
        o=I.Own(*(np.array(v) for v in zip(*ow)),s[par],e[par]); B=10.**rng.uniform(.3,3); top=I.steep(o,B)
        if np.isfinite(top):
            b=B*(1+rng.exponential(size=60)); note("steep late",late.value(np.column_stack([b,rng.uniform(0,1.5,60)*b]))-top)
            pl=[I._place(v,u,first)[1] for v,u in zip(b[:12],rng.uniform(-1,1,12)) if u>-1]; note("steep early",early.value(np.array(pl))-top)
        if first==0 and (w.x.size or np.any(w.low>0)):
            si,be=10.**rng.uniform(-.5,3),10.**rng.uniform(-2,3); T=I.early_tail(w,si,be); note("early tail",early.value(np.column_stack([be*rng.random(80),si*(1+rng.exponential(size=80)*3)]))-T)
        for cl,we in (("falling",False),("falling",True),("square",False),("log",False),("rising",False)):
            if cl=="log" and np.any(w.x==0): continue
            of=S.Tilted(w,cl,we); s0=10.**rng.uniform(-3,2); more=s0*(1+rng.exponential(size=60)*5); P=lambda v:np.subtract(*(k.at for k in of.values(v)))
            T=of.beyond(s0); 
            if np.isfinite(T): note(f"beyond {cl} {we}",P(more)-T)
            if of.open and s0<=1: note("before log",P(s0*rng.random(60))-of.before(s0))
        st_=S.Steep(w); s0=10.**rng.uniform(-6,0)
        if st_.open: note("before MusaOkumoto",np.subtract(*(k.at for k in st_.values(s0*rng.random(60))))-st_.before(s0))
for k,v in st.items(): print(k,"members",v[0],"above",v[1],"worst %.2g"%v[2])
