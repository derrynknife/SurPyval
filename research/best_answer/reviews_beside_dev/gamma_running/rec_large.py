"""large_shapes.py again, with my own bookkeeping: any nan, and the boxes with the least room by part."""
import numpy as np,json,sys
from multiprocessing import Pool
import large_shapes as L, middle as M
from ball import I,as_i
from tables import PQt
def run(j):
    rec=[];nan=[0]
    w0=M.Shapes.worst
    def worst(self,sg,a,b,pick=None):
        out=w0(self,sg,a,b,pick); nan[0]+=sum(int(np.isnan(o).sum()) for o in out)
        for low,o in zip((True,False),out):
            m=np.where(o>0,o,np.inf); i=np.unravel_index(np.argmin(m),m.shape); z=(self.low if low else self.high)["z"]; p=np.arange(len(self.e.lo)) if pick is None else pick
            if np.isfinite(m[i]): rec.append((float(m[i]),"low" if low else "high",float(self.e.lo[p[i[0]]]),float(self.e.hi[p[i[0]]]),float(sg.lo[i[0]]),float(sg.hi[i[0]]),float(z[i[1]]),float(self.h),float(a.lo[i[0]]),float(a.hi[i[0]]),float(b.lo[i[0]]),float(b.hi[i[0]])))
        return out
    M.Shapes.worst=worst
    # nan in the parts that python's min would hide
    mn=[0]; omin=np.ndarray.min
    ed=L.EDGES[j[0]:j[1]+1]; e=I(ed[:-1],ed[1:]); z,h=((3.0,.02) if j[0]<250 else (2.76,.02) if j[0]<400 else (2.62,.01)); sh=L.Shapes(e,-4.2,z,h)
    bad=0
    for d in (sh.low,sh.high):
        for k,v in d.items():
            if k=="z": continue
            for q in ((v.lo,v.hi) if isinstance(v,I) else (v,)): bad+=int((~np.isfinite(q)).sum())
    neg=L.negative(sh); 
    r=L.chunk(j); M.Shapes.worst=w0
    rec.sort(); return j,bad,nan[0],neg,{k:float(v) for k,v in r.items()},rec[:6]+[min((q for q in rec if q[4]>=s0 and q[5]<=s1),default=None) for s0,s1 in ((-1,0),(0,.6),(.6,3),(3,30),(30,300))]
if __name__=="__main__":
    jobs=[(i,i+50) for i in range(0,L.CELLS,50)]
    with Pool(4) as p, open("rec_large.jsonl","w") as f:
        for r in p.imap(run,jobs): f.write(json.dumps(r)+"\n"); f.flush()
