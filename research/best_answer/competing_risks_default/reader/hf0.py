import surpyval as sp; m=sp.CompetingRisks.fit([3.,5.],[None,None]); print(m.hf(4.)); r=sp.from_dict(m.to_dict()); 
for f in("df","sf","hf"): 
    try: print(f,getattr(r,f)(4.))
    except Exception as e: print(f,type(e).__name__,e)
