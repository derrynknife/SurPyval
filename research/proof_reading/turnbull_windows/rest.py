import json, traceback, warnings, surpyval as sp; warnings.simplefilter("ignore")
inf=float("inf")
for est in ("Kaplan-Meier",):
  for tl in ([1,1,-inf,-inf],[0,0,0,0]):
    m=sp.Turnbull.fit(xl=[3,2,1,0],xr=[4,4,3,2],c=[2]*4,n=[6,7,4,2],tl=tl,tr=[4,4,inf,3],turnbull_estimator=est)
    r=type(m).from_dict(json.loads(json.dumps(m.to_dict(with_data=True))))
    for f in ("maximum_exists","maximum_check"):
        try: v=getattr(r,f); v=v().status if callable(v) else v; print(f,v)
        except Exception: print(f, traceback.format_exc()[-420:])
