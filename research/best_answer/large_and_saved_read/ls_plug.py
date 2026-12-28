# logs each use of the shortened steps of delta_method_se
import sys,os,numpy as np
from surpyval.utils import linalg as L
S=L._SHORTER; F=open(os.environ["LSLOG"]+str(os.getpid()),"a")
class Log:
    def __iter__(self):
        f=sys._getframe(1); before=np.array(f.f_locals["col"]); k=0
        fn=f.f_locals["func"]; at=f.f_locals["at"]
        def note(k):
            v=f.f_locals; c=np.array(v["col"]); i=v["i"]; m=np.isfinite(at)&~np.isfinite(before); g=m&np.isfinite(c)
            F.write(repr((os.environ.get("PYTEST_CURRENT_TEST","")[-110:],fn.__qualname__[:60],"i",i,"mle",float(v["mle"][i]),"step",float(v["step"][i]),"miss",int(m.sum()),"mended",int(g.sum()),"zeros",int((c[g]==0).sum()),"last",k))+"\n"); F.flush()
        try:
            for s in S: k=s; yield s
        finally: note(k)
L._SHORTER=Log()
