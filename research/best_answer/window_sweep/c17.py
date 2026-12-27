import sys; sys.path.insert(0,".")
src=open("c16.py").read(); pre=src[:src.index("# bootstrap refits")]; mid=src[src.index("# growth models"):src.index("for nm in(\"InflectionS\"")]
exec(pre); exec(mid)
for nm in("SplineNHPP","RayleighDefects","YamadaDelayedS"):
    F=find(nm); F=F() if isinstance(F,type) else F
    try: a,b=F.fit(**mk(rec)),F.fit(**mk(recB)); print(nm,a.mcf([5.,10.,20.]) if hasattr(a,"mcf") else a.cif([5.,10.,20.]),(b.mcf if hasattr(b,"mcf") else b.cif)([5.,10.,20.]),getattr(a,"params",None),getattr(b,"params",None))
    except Exception as e: print(nm,repr(e)[:300])
