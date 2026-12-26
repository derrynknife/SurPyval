import mpmath as mp,re,sys
mp.mp.dps=60
# late entries, exact and running rows: the log-likelihood at (a, q), and at a = 0
def ll(a,v,rows):
    q=mp.exp(v); t=mp.mpf(0)
    for x,c,n,e in rows:            # y = k - 1; masses from the entry on
        y=x-1 if c==0 else x; w=lambda k:mp.fprod((a+q*j)/(j+1) for j in range(e,k))
        # sum over all from the entry: (sum of all f - sum below e)/f(e)
        r=a/q
        if a==0: whole=-mp.log(-mp.expm1(v)); below=lambda k:sum(q**j/mp.mpf(j) for j in range(1,k)); base=whole-below(e); top=(q**y/mp.mpf(y)) if c==0 else whole-below(y)
        else:
            lf=lambda j:mp.gamma(r+j)/mp.gamma(r)/mp.factorial(j)*q**j; whole=mp.exp(-r*mp.log(-mp.expm1(v))); below=lambda k:sum(lf(j) for j in range(k)); base=whole-below(e); top=lf(y) if c==0 else whole-below(y)
        t+=n*mp.log(top/base)
    return t
def best(a,rows):
    f=lambda s:ll(a,-mp.exp(s),rows); lo,hi=mp.mpf(-60),mp.mpf(2); g=(mp.sqrt(5)-1)/2; G=[(f(mp.mpf(s)),s) for s in range(-60,3,2)]; s0=max(G)[1]; lo,hi=mp.mpf(s0-2),mp.mpf(s0+2)
    for _ in range(90):
        m1,m2=hi-g*(hi-lo),lo+g*(hi-lo)
        if f(m1)>f(m2): hi=m2
        else: lo=m1
    return f(lo),lo
if __name__=='__main__':
    for line in open('nbx2.txt')  # (what nbx2.py printed):
        if not line.startswith('   ('): continue
        L=[eval(z) for z in re.findall(r'\[[^\[\]]*\]',line)[:4]]; rows=[(int(a),b,c,int(d)) for a,b,c,d in zip(*[ [int(v) for v in z] for z in L])]; print('rows (x, c, n, tl)',rows)
        e=best(mp.mpf(0),rows); print('   the edge a = 0:',mp.nstr(e[0],16),'at log q = -exp(%s)'%mp.nstr(e[1],6))
        for k in (2,3,5,8,12,16): b=best(mp.mpf(10)**-k,rows); print('   a = 1e-%d:'%k,'less than the edge by',mp.nstr(e[0]-b[0],6))
        for a in ('0.03','0.1','0.3','1','3','30'): b=best(mp.mpf(a),rows); print('   a =',a,': less by',mp.nstr(e[0]-b[0],6))
