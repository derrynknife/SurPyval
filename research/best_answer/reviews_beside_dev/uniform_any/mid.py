from more import *; bad=0; n=0
for j in range(150):
    r=np.random.default_rng([281228,96,j]); m=int(r.choice([25,60,200])); kw=make(r,m,("r","rl","ril","rL","rliL","rilLT","rT","iT","lLT")[j%9]); 
    if j%4==0: kw={k:np.round(v) if k in("xl","xr") else v for k,v in kw.items()}; kw["tl"]=np.minimum(kw["tl"],np.where(np.isfinite(kw["xl"]),kw["xl"],kw["xr"])-1); kw["tr"]=np.maximum(kw["tr"],np.where(np.isfinite(kw["xr"]),kw["xr"],kw["xl"])+1)
    if j%5==0: kw["n"]=r.integers(1,9,m)
    try: M=sp.Uniform.fit(**kw)
    except Exception as e: print(j,m,str(e)[:200],flush=True); continue
    R=rows(**kw); B,_=best(R,[tuple(M.params)]); v=float(L(R,*M.params)); n+=1
    if B[0][0]>v+1.1e-6: bad+=1; print("HIGHER",j,m,M.maximum,B[0],v,M.params)
    if M.maximum!="verified": print(j,m,M.maximum,M.maximum_gap)
print(n,"fits; higher:",bad)
