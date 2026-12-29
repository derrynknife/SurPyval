# every law that a fit was called a local maximum for: a member on the way to it, worked out by my own integrals
import sys,re; src=open("../gg5.py").read(); sys.argv=["x","gg","0"]; exec(src[:src.index("if len(sys.argv)>3")])
import surpyval as sp; from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W; import time
O={}
for f in glob.glob("../gg1n_gg_*.pkl"): O.update(pickle.load(open(f,"rb")))
end=time.time()+330; n=0; bad=[]; mx=0; kinds={}
for s in sorted(O):
    if O[s][0][0] not in("local maximum","no finite maximum") or time.time()>end: continue
    if O[s][0][0]!="local maximum" and s%4: continue
    x,kw,_=G.data(s); d=sp.SurpyvalData(x if (kw["c"]==2).any() else x[:,0],**kw); law=W.best_law(sp.GeneralizedGamma,d); m=W.member_beside(sp.GeneralizedGamma,d,law)
    if m is None: bad.append((s,"no member beside",law)); continue
    e=ll(s,m); n+=1; k=(O[s][0][0],law.kind,law.side); kinds[k]=kinds.get(k,0)+1; mx=max(mx,abs(e-law.log_likelihood))
    if abs(e-law.log_likelihood)>1e-4 or (O[s][0][0]=="local maximum" and not e>O[s][0][2]+1e-6): bad.append((s,O[s][0],law,m.tolist(),e))
print("laws",n,"greatest difference of a member beside, by my integrals, from the law's value %.1e"%mx,kinds); [print(b) for b in bad]
