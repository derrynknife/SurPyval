"""Independent reference: growth likelihoods in mpmath from raw rows.
rows: (system, a, b, n) n=None exact failure at b (watched a..b), n>=0 count in (a,b]."""
import mpmath as mp, numpy as np, warnings
mp.mp.dps=60
M=mp.mpf
def parts(name,s,t):
    """(cif, log rate) to a scale at shape s"""
    t=M(t)
    if name=="GO": return -mp.expm1(-s*t), (mp.log(s)-s*t)
    if name=="YA": return 1-(1+s*t)*mp.exp(-s*t), 2*mp.log(s)+(mp.log(t) if t>0 else mp.ninf)-s*t
    if name=="RA": return -mp.expm1(-s*t*t/2), mp.log(s)+(mp.log(t) if t>0 else mp.ninf)-s*t*t/2
    if name=="MO": return mp.log1p(s*t), mp.log(s)-mp.log1p(s*t)
    if name=="PL": return (t**s if t>0 else M(0)), (mp.log(s)+(s-1)*mp.log(t) if t>0 else mp.ninf if s>1 else mp.inf)
    if name=="CL":
        return ((mp.expm1(s*t)/s if s!=0 else t), s*t)
def inc(name,s,a,b):
    a=M(a);b=M(b);w=b-a
    if name=="GO": return mp.exp(-s*a)*-mp.expm1(-s*w)
    if name=="YA": return mp.exp(-s*a)*((1+s*a)*-mp.expm1(-s*w)-s*w*mp.exp(-s*w))
    if name=="RA": return mp.exp(-s*a*a/2)*-mp.expm1(-s*w*(a+b)/2)
    if name=="MO": return mp.log1p(s*w/(1+s*a))
    if name=="PL": return b**s if a==0 else a**s*mp.expm1(s*mp.log(b/a))
    if name=="CL": return mp.exp(s*a)*mp.expm1(s*w)/s if s!=0 else w
def P(name,s,rows):
    s=M(s); N=0; tot=M(0); v=M(0); mem={}
    def f(t):
        if t not in mem: mem[t]=parts(name,s,t)
        return mem[t]
    for _,a,b,n in rows:
        d=inc(name,s,a,b); tot+=d
        if n is None: N+=1; v+=f(b)[1]
        elif n>0:
            N+=n
            if d<=0: return mp.ninf
            v+=n*mp.log(d)-mp.loggamma(n+1)
    return v-N*mp.log(tot)+N*mp.log(N)-N
def limit0(name,rows):
    """value of the near limit(s): c t**p, and c/t if all start>0 (MO, PL)"""
    out={}
    def lim(G,lg):
        N=0;tot=M(0);v=M(0)
        for _,a,b,n in rows:
            d=G(b)-G(a);tot+=d
            if n is None:N+=1;v+=lg(b)
            elif n>0:N+=n;v+=n*mp.log(d)-mp.loggamma(n+1)
        return v-N*mp.log(tot)+N*mp.log(N)-N
    if name in("GO","MO"): out["const"]=lim(M,lambda t:M(0))
    if name in("YA","RA"): out["rise"]=lim(lambda t:M(t)**2/2,lambda t:mp.log(M(t)) if t>0 else mp.ninf)
    if name in("MO","PL") and min(r[1] for r in rows)>0: out["1/t"]=lim(lambda t:mp.log(M(t)),lambda t:-mp.log(M(t)))
    return out
def search(name,rows,lo=-9,hi=9,k=91,extra=()):
    """best (value,s): log grid of shapes in units of one over the span, then golden section at every local peak"""
    T=max(r[2] for r in rows); a0=min(r[1] for r in rows)
    W=T-a0
    if name in("GO","YA","CL"): u=1/M(W)
    elif name=="RA": u=2/(M(T)**2-M(a0)**2)
    elif name=="MO": u=1/M(T)
    else: u=1/mp.log(M(T)/M(a0)) if a0>0 else M(1)
    best=(mp.ninf,None)
    for sg in ((1,-1) if name=="CL" else (1,)):
        g=sorted([M(x) for x in np.linspace(lo,hi,k)]+[mp.log10(M(e)/u) for e in extra if e>0])
        f=lambda q:P(name,sg*u*M(10)**q,rows)
        v=[f(q) for q in g]
        for i in range(len(g)):
            if (i==0 or v[i]>=v[i-1]) and (i==len(g)-1 or v[i]>=v[i+1]) and v[i]>best[0]-5 and v[i]>mp.ninf:
                l,h=g[max(i-1,0)],g[min(i+1,len(g)-1)]
                r=(mp.sqrt(5)-1)/2
                c,d=h-r*(h-l),l+r*(h-l);fc,fd=f(c),f(d)
                for _ in range(38):
                    if fc>fd:h,d,fd=d,c,fc;c=h-r*(h-l);fc=f(c)
                    else:l,c,fc=c,d,fd;d=l+r*(h-l);fd=f(d)
                for q,w in((c,fc),(d,fd),(g[i],v[i])):
                    if w>best[0]:best=(w,sg*u*M(10)**q)
    return best
def ll(name,params,rows):
    """log-likelihood at the model's own parameters"""
    p=[M(float(x)) for x in params]
    if name=="GO":s=p[1];A=p[0]
    if name=="YA":s=p[1];A=p[0]
    if name=="RA":s=1/p[1]**2;A=p[0]
    if name=="MO":s=p[0]*p[1];A=1/p[1]
    if name=="PL":s=p[1];A=p[0]**(-s)
    if name=="DU":s=p[0];A=p[1];name="PL"
    if name=="CL":s=p[1];A=mp.exp(p[0])
    N=0;tot=M(0);v=M(0)
    for _,a,b,n in rows:
        d=inc(name,s,a,b);tot+=d
        if n is None:N+=1;v+=parts(name,s,b)[1]
        elif n>0:N+=n;v+=n*mp.log(d)-mp.loggamma(n+1)
    return v+N*mp.log(A)-A*tot
def shape(name,params):
    p=[float(x) for x in params]
    return {"GO":p[1],"YA":p[1],"RA":p[1]**-2.0,"MO":p[0]*p[1],"PL":p[1],"DU":p[0],"CL":p[1]}[name]
def data(rows):
    from surpyval.utils.recurrent_utils import handle_xicn
    # each window (maximal chain) as its own item: independent for an NHPP
    x,i,c,n,tl=[],[],[],[],[];item=-1;prev=None
    for sysm,a,b,m in rows:
        if prev!=(sysm,a): item+=1;first=a
        prev=(sysm,b)
        i.append(item);tl.append(first)
        if m is None: x.append([b,b]);c.append(0);n.append(1)
        else: x.append([a,b]);c.append(2);n.append(m)
    return handle_xicn(np.array(x,float),i=i,c=c,n=n,tl=tl,as_recurrent_data=True)
