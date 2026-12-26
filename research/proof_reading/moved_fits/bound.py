"""maximum_check() on the small samples with a higher point: usage bound.py PART OUT"""
import sys,json,time,signal
exec(open(__file__.replace("bound.py","spike.py")).read().split("for a,q,s in")[0]); warnings.simplefilter("ignore")
part=int(sys.argv[1]); O={}
def stop(*a): raise TimeoutError
signal.signal(signal.SIGALRM,stop)
for s in range(120):
    x,Z,c=data(part,s)
    for a in Fs:
        try: m=Fs[a].fit(x,Z,c=c)
        except Exception: continue
        if m.maximum!="local maximum": continue
        t=time.time(); signal.alarm(45)
        try: k=m.maximum_check(); O[f"{a} {part}/{s}"]=[k.status,k.by,k.why[:25],time.time()-t,bool(getattr(m,"_no_highest_point",False))]
        except TimeoutError: O[f"{a} {part}/{s}"]=["timeout",None,"",45,None]
        signal.alarm(0); json.dump(O,open(sys.argv[2],"w"))
