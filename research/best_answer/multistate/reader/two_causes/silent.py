import sys,glob; from claims import *
seen=[json.loads(l) for f in glob.glob("o.*") for l in open(f)]
for o in seen:
    if o["fit"]!="not proven" or o["exists"] is True or not (max(o["b"])>50 or min(o["b"])<.02): continue
    r,lo,hi,c=sample(o["s"]); cc=np.where(c<0,1,np.where(lo<hi,2,0)); e=np.array(["ab"[i] if i>=0 else None for i in c],object); pair=o["pair"].split("/")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.ParametricCompetingRisks.fit(np.c_[lo,hi],e,c=cc,dist={k:getattr(sp,p) for k,p in zip("ab",pair)}); a=(m.maximum,-m.neg_ll(),[m.models[d].params.round(4).tolist() for d in "ab"])
        except Exception as x: a=repr(x)[:90]
    print(o["s"],o["pair"],a,[str(u.message)[:50] for u in w],[(float(l),float(h),"abr"[i]) for l,h,i in zip(lo,hi,c)],flush=True)
