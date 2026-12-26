# NegativeBinomial in windows: of the fits that say "no finite maximum", those where a member is above every edge law that the search finds
exec(open('window_nbf.py').read().split("while time.time()-T0<50")[0])
tot=no=0; bad=[]; un=0
while time.time()-T0<50:
    exec("\n".join(l[4:] for l in open('window_nbf.py').read().split("while time.time()-T0<50:\n")[1].split("    try: D=")[0].splitlines()))
    try: D=sp.SurpyvalData(y.astype(float),c,n,tl=tl.astype(float),tr=tr); R0=W.windowed(D)
    except Exception: continue
    if R0 is None: continue
    try: m=sp.NegativeBinomial.fit(y.astype(float),c=c,n=n,tl=tl.astype(float),tr=tr)
    except Exception: continue
    tot+=1
    if m.maximum!='no finite maximum': continue
    no+=1; e=max(W.edges(R0),key=lambda e:e.log_likelihood)
    u=np.linspace(-9,8,60); v=-np.exp(np.linspace(-9,4,50)); U,V=(q.ravel() for q in np.meshgrid(u,v)); val=np.nan_to_num(R0.at(U,V)[0],nan=-1e300); best=-1e300
    for i in np.argsort(-val)[:4]:
        o=minimize(lambda q:-np.nan_to_num(R0.at(np.array([q[0]]),-np.exp(np.array([q[1]])))[0][0],nan=-1e300) if q[0]<12 else 1e9,(U[i],np.log(-V[i])),method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-11,maxiter=400))
        if -o.fun>best: best=-o.fun; at=(float(np.exp(o.x[0])),float(np.exp(-np.exp(o.x[1]))))
    if best>e.log_likelihood+1e-6: bad.append((round(best-e.log_likelihood,6),s,e.kind,at))
print(b,'to',s,'fits',tot,'no finite maximum',no,'of them with a member above every edge law found',len(bad),sorted(bad,reverse=True)[:6])
