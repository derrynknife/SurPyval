"""Each bound by itself against members inside its own cell: the least room left, which must not be below 0."""
import sys,time,numpy as np,surpyval as sp,warnings
warnings.simplefilter('ignore'); np.seterr(all='ignore'); which=sys.argv[1]; T=time.time(); res={}
def note(k,room,info=None):
    a=res.setdefault(k,[0,0,np.inf,None]); a[0]+=1; a[1]+=room<-1e-7
    if room<a[2]: a[2]=float(room); a[3]=info
if which in('gg','gf'):
    from surpyval.univariate.parametric import _generalized_gamma_censored as G,_generalized_f_maximum as F
    from surpyval.univariate.parametric._maximum_exists import failure_ranges,meeting_time,chance_rises
    from surpyval.univariate.parametric._shape_profile import scaled,climb,shapes,terms,Shapes
def data(s):
    rng=np.random.default_rng([8080,s]); N=int(rng.choice([5,12,40,150])); x=np.exp(rng.normal(0,1,N)*rng.choice([.3,1])); 
    if rng.random()<.3: x[0]=x.min()*10.**rng.uniform(-3,-.5)
    c=rng.choice([[0],[0,0,1],[0,1,-1,2],[2,2,1]][int(rng.integers(0,4))],N); hi=np.where(c==2,x*(1+10.**rng.uniform(-3,.7,N)),x); n=rng.integers(1,7,N)
    r=failure_ranges(sp.GeneralizedGamma,sp.SurpyvalData(np.column_stack([x,hi]),c,n))
    if not len(r.start) or meeting_time(r) is not None or (r.one_sided and not chance_rises('log',r)): return None
    return scaled(r[0],r[1],r[2]).rows,rng
s=0
while time.time()-T<45:
    s+=1
    if which=='nb': break
    g=data(s)
    if g is None: continue
    R,rng=g; n=R.units; st=climb(G._LAW,R,np.zeros(1),np.ones(1),np.zeros(1))
    if which=='gg':
        cu=(G.cut_off(R,G.GENERALIZED_GAMMA),G.cut_off(R.mirrored(),G.GENERALIZED_GAMMA)); start=(0.,float(st.rho[0]),float(st.a[0]))
        for sign in (1.,-1.):
            q=np.geomspace(8,.25,25)*np.exp(rng.uniform(0,.2)); S=G._path(R,sign*q,start,3e-4,cu)
            for w in (2,4,8):
                k=np.arange(0,25,w); C=G._cells(n,Shapes(*(v[k] for v in S)))
                for j in range(1,len(k)): 
                    if np.isfinite(C[j]): note('GG cells, width %d'%w,C[j]-np.max(S.low[k[j-1]:k[j]+1]),(s,sign))
                i=k[1]; note('GG below the least shape',G._cells(n,Shapes(*(v[i:] for v in S)))[0]-np.max(np.r_[S.low[:i+1],-np.inf if cu[0 if sign>0 else 1] is None else cu[0 if sign>0 else 1].value]),(s,sign))
        half=10.**rng.uniform(-3,-1.1,6); m=rng.uniform(-.25+half,.25-half); m=np.where(np.abs(m)<half,np.sign(m)*half,m); up,_,rho,a=G._near_normal(R,(m-half,m+half),np.repeat(st.rho,6),np.repeat(st.a,6),3e-4)
        for i in range(6):
            t=np.linspace(m[i]-half[i],m[i]+half[i],9); pk=climb(G._LAW,R,t,np.full(9,rho[i]),np.full(9,a[i])); note('GG next to the Normal',up[i]-np.nanmax(pk.value-pk.error),(s,m[i],half[i]))
        # laws cut off above, any place and rate, against _most
        c0=cu[0]
        if c0 is not None:
            e=np.r_[np.full(len(R.r),np.inf),R.l,R.e]; b=np.r_[R.r,np.full(len(R.l),-np.inf),R.s]; nn=np.r_[R.n_r,R.n_l,R.n_i]; top=max(np.max(R.x,initial=-np.inf),np.max(b,initial=-np.inf))
            for _ in range(20):
                cut=c0.cut+(0 if rng.random()<.4 else 10.**rng.uniform(-6,0)); rate=c0.rate*np.exp(rng.normal(0,.2)); 
                if cut<top or (cut==top and np.max(b,initial=-np.inf)>=cut): continue
                Fy=lambda y:np.exp(rate*np.minimum(y-cut,0)); v=np.sum(R.n_x*(np.log(rate)+rate*(R.x-cut)))+np.sum(nn*np.log(Fy(e)-Fy(b))); note('power law, _most',c0.high-v,s)
    else:
        x=rng.uniform(-2.5,2.5,4); rho=np.repeat(st.rho,4); a=np.repeat(st.a,4); up=F._along(R,x,1e9,(rho,a)); up=np.minimum(up,F._along(R,x,-1e9,(rho,a))); z=rng.normal(0,1,(60,2))
        def two(p,rate,m0):
            lf=lambda z:np.where(z<0,p*z,-(1-p)*z)+np.log(p*(1-p)); FF=lambda z:np.where(z<=0,(1-p)*np.exp(p*np.minimum(z,0)),1-p*np.exp(-(1-p)*np.maximum(z,0))); y=lambda t:rate*(t-m0); LS=lambda z:np.where(z>=0,np.log(p)-(1-p)*z,np.log1p(-(1-p)*np.exp(p*np.minimum(z,0)))); LF=lambda z:np.where(z<=0,np.log(1-p)+p*z,np.log1p(-p*np.exp(-(1-p)*np.maximum(z,0)))); btw=lambda a,b:np.where(a>0,LS(a)+np.log(-np.expm1(LS(b)-LS(a))),LF(b)+np.log(-np.expm1(LF(a)-LF(b))))
            return np.sum(R.n_x*(lf(y(R.x))+np.log(rate)))+np.sum(R.n_r*LS(y(R.r)))+np.sum(R.n_l*np.log(FF(y(R.l))))+np.sum(R.n_i*btw(y(R.s),y(R.e)))
        from scipy.optimize import minimize
        Tp=[]
        for i in range(4):
            p=1/(1+np.exp(-x[i])); o=min((minimize(lambda v:-np.nan_to_num(two(p,np.exp(v[0]),v[1]),nan=-1e300,neginf=-1e300),[1.,q],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-9)) for q in np.quantile(np.r_[R.x,R.r,R.l,R.e],[.3,.7])),key=lambda o:o.fun); Tp.append(-o.fun); note('GF along s, to s = 0',up[i]+o.fun,(s,x[i]))
        o=np.argsort(x); x,Tp=x[o],np.array(Tp)[o]; p=1/(1+np.exp(-x))
        for i in range(3): note('GF along p, from below',Tp[i]+n*np.log(p[i+1]/p[i])-Tp[i+1],s); note('GF along p, from above',Tp[i+1]+n*np.log((1-p[i])/(1-p[i+1]))-Tp[i],s)
if which=='nb':
    from surpyval.univariate.parametric import _negative_binomial_windows as W
    while time.time()-T<45:
        s+=1; rng=np.random.default_rng([8181,s]); N=int(rng.choice([3,6,20])); y=rng.integers(0,40,N); lo=np.minimum(rng.integers(0,9,N)*(rng.random(N)<.6),y); hi=np.where(rng.random(N)<.5,np.inf,y+rng.integers(0,20,N)); c=rng.integers(0,3,N)
        first=np.where(c==2,lo,y); last=np.where(c==1,hi,y); n=rng.integers(1,6,N).astype(float)
        if not np.any(((first>lo)|(last<hi))&np.isfinite(last)): continue
        R=W._Rows(first.astype(float),last.astype(float),lo.astype(float),hi.astype(float),n); cells=W._cells(); cells=cells[np.isfinite(cells[:,1])]
        for _ in range(int(rng.integers(0,5))): cells=W._halves(cells[rng.permutation(len(cells))[:60]],int(rng.integers(0,2)))
        cells=cells[rng.permutation(len(cells))[:40]]
        rough=R.rough(cells); f=R.all_far|(cells[:,3]<0); fine=np.full(len(cells),np.inf); fine[f]=R.fine(cells[f])[0]; corner=R.corner(cells) if R.early else fine*np.inf
        ended=np.full(len(cells),np.inf)
        if R.ended is not None: ended=R.ended.fine(cells)[0]
        for i,k in enumerate(cells):
            u=np.r_[rng.uniform(max(k[0],-30),k[1],10),k[1]]; v=np.r_[rng.uniform(max(k[2],-30),k[3],9),k[3],max(k[2],-30)]; v=np.minimum(v,-1e-12); val,_=R.at(u,v); m=np.nanmax(val)
            for nm,b in (('rough',rough),('fine',fine),('corner',corner),('fine, rows that end',ended)):
                if np.isfinite(b[i]) and np.isfinite(m): note('NB '+nm,b[i]-m,(s,k.round(4).tolist()))
print(which,s); [print('  %-28s tried %6d broken %4d least room %.3g %s'%(k,*v)) for k,v in res.items()]
