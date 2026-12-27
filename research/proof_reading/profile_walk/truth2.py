"""The walks that end otherwise: how low the likelihood is at the end of the new walk, and is there a lower place (a maximum) further on."""
src=open("pairs.py").read(); import sys
sel=[("alt",1,1,-60.),("alt",2001,1,6.),("alt",6,0,-60.)]
for kind,i,p,d in sel:
    sys.argv=["x","/dev/null",str(i),str(i+1),"/tmp/claude-0/s/033617894777/scratchpad"]+(["alt"] if kind=="alt" else [])
    s=src.replace("            for d in (0.,-6.,6.,-20.,-60.):","            for d in WANT[1:] if p==WANT[0] else ():").replace("cur.append([int(p),d,go(OLD,fun,x,p,os,fl),go(NEW,fun,x,p,os,fl)])","trace(fun,x,p,os,fl,float(res.fun))")
    def trace(fun,x,p,os,fl,best):
        for nm,m in (("old",OLD),("new",NEW)):
            pts=[]; q=m.profile_point
            def rec(*a):
                v=q(*a)
                if v is not None and np.isfinite(v[0]): pts.append((a[3],v[0]))
                return v
            m.profile_point=rec
            with np.errstate(all="ignore"): v=m.walk_profile(fun,x,p,os,fl)
            m.profile_point=q; pts.sort(); lo=min(pts or [(0,0)],key=lambda t:t[1]); pts=pts or [(0,0)]; print("  ",nm,v.kind if v else None,"in the fit's units: its own answer %.9f"%best,"start",[round(t,3) for t in (OLD.to_log(float(x[p])),)],"lowest met %.9f at %.3f"%(lo[1],lo[0]),"walked over [%.1f, %.1f]"%(pts[0][0],pts[-1][0]),"value there",[round(pts[0][1],9),round(pts[-1][1],9)])
    print(kind,i,"parameter",p,"displaced",d); g=globals(); g["WANT"]=(p,d); s=s.replace("except Exception as e: rec=[type(e)","except ZeroDivisionError as e: rec=[type(e)"); exec(compile(s,"pairs","exec"),g)
