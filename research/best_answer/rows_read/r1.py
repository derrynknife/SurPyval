# My own: every row of ages from {-inf,1,2,3,4,inf}, every flag, one column or two, window; taken/refused and terms against the page's table, written anew.
import itertools,warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
inf=np.inf; G=[-inf,1.,2.,3.,4.,inf]
def want(a,b,c,l,r,two):
    """the set K, 'exact' or None (refused)"""
    if not l<r: return None
    if two:
        if a>b or (np.isinf(a) and np.isinf(b)): return None
        if a<b:
            if c not in(None,2): return None
            if b==inf: kind,x=1,a
            elif a==-inf: kind,x=-1,b
            else: return (a,b) if l<=a and b<=r else None
        else: kind,x=(0 if c in(None,2) else c),a
    else:
        if c==2: return None
        kind,x=(0 if c is None else c),a
    if np.isinf(x): return "infinite"
    if kind==0: return ("at",x) if l<x<=r else None
    if kind==1: return (x,r) if l<x<r else None      # (l==x: the page's first exception)
    return (l,x) if l<x<=r else None
def terms(d):
    T=[("at",v,n) for v,n in zip(d.x_o,d.n_o)]+[(v,inf,n) for v,n in zip(d.x_r,d.n_r)]+[(-inf,v,n) for v,n in zip(d.x_l,d.n_l)]+[(p,q,n) for p,q,n in zip(d.x_il,d.x_ir,d.n_i)]
    return T,[(p,q,n) for p,q,n in zip(d.tl_unique,d.tr_unique,d.n_t_unique)]
bad=0;ok=0;legal=[]
for l,r in itertools.product(G,G):
    for c in(None,-1,0,1,2):
        for two in(0,1):
            for a,b in(itertools.product(G,G) if two else [(v,v) for v in G]):
                w=want(a,b,c,l,r,two)
                if w=="infinite": continue
                for way in range(3 if two else 2):
                    kw=dict(tl=[l],tr=[r]) if way!=1 else dict(t=[[l,r]])
                    kw.update(dict(xl=[a],xr=[b]) if two and way==2 else dict(x=[[a,b]] if two else [a]))
                    try: d=sp.SurpyvalData(c=None if c is None else [c],n=[3],**kw); g=terms(d)
                    except ValueError: g=None
                    if w is None: good=g is None
                    elif g is None: good=False
                    else:
                        win=[] if np.isinf(l) and np.isinf(r) else [(l,r,3)]
                        good=g==([(w[0],w[1],3)],win); 
                        if way==0: legal.append((a,b,c,l,r,two,w))
                    ok+=good; bad+=not good
                    if not good and bad<8: print("DIFFERS",dict(a=a,b=b,c=c,l=l,r=r,two=two,way=way),w,g)
print("right",ok,"wrong",bad,"legal two columns",sum(q[5] for q in legal),"one",sum(not q[5] for q in legal))
# Lemma 2 and the likelihood, with a limited share, a zero-inflated and a Weibull law: random sets of legal rows
from scipy.stats import weibull_min
L2=[q for q in legal if q[5]]
g=np.random.default_rng(1); worst=0
for k in range(300):
    Q=[L2[i] for i in g.integers(0,len(L2),12)]; n=g.integers(1,4,12)
    a=g.permutation(4)*0; cc=[2 if q[0]!=q[1] else (0 if q[2] in(None,2) else q[2]) for q in Q]
    s=np.sort(g.uniform(.3,9,4)); G2={-inf:-inf,1.:s[0],2.:s[1],3.:s[2],4.:s[3],inf:inf}
    d=sp.SurpyvalData([[G2[q[0]],G2[q[1]]] for q in Q],c=cc,n=n,tl=[G2[q[3]] for q in Q],tr=[G2[q[4]] for q in Q])
    al,be,p=4.,1.7,(1. if k%2 else .7)
    F=lambda v:0. if v==-inf else (1. if v==inf else p*weibull_min.cdf(v,be,scale=al))   # never failing is a life of inf
    ll=0
    for q,m in zip(Q,n):
        w=q[6]; den=F(G2[q[4]])-F(G2[q[3]])
        num=p*weibull_min.pdf(G2[w[1]],be,scale=al) if w[0]=="at" else F(G2[w[1]])-F(G2[w[0]])
        ll+=m*(np.log(num)-np.log(den))
    got=-sp.Weibull._neg_ll_func(d,al,be,0,0,p); worst=max(worst,abs(got-ll))
print("log-likelihood off by at most",worst)
