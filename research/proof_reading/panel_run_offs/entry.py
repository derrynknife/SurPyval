"""Forward clock: units that start in b die in the first year or never; those that come to b later do not die."""
import warnings,numpy as np,surpyval as sp
ILL=[("a","b"),("a","d"),("b","d")]
for clock in ("forward","reset"):
  for law in (sp.Weibull,sp.LogNormal):
    paths=["bd"]*4+["bbbbb"]*5+["aabbb","abbbb","aaabb","aad","ad","aaad","aaaab","aabbb"]
    x=[t for p in paths for t in range(len(p))]; I=[k for k,p in enumerate(paths) for _ in p]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m=sp.ParametricPanelMultiState.fit(x,list("".join(paths)),i=I,transitions=ILL,dist=law,clock=clock)
    print(clock,law.name,m.maximum,float(m.neg_ll()),[np.round(m.models[t].params,5).tolist() for t in ILL]); [print("    ",str(v.message)[:330]) for v in w if "fewer" not in str(v.message)]
    try: print("     P(d by 1|enter b at 2.0) by the model:",m.predict(1.0,s=2.0,from_state="b") if hasattr(m,"predict") else "")
    except Exception as e: print("    ",type(e).__name__,str(e)[:100])
