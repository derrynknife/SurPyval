import warnings,sys,time;
from trial import *
# failures at 1,1.5,6 hours after the watch began, watched 10 hours, from hour `off`
for off in (30.,100.,300.,1000.):
    x=[off+1,off+1.5,off+6,off+10]; rows=[(0,off,x[0],None),(0,x[0],x[1],None),(0,x[1],x[2],None),(0,x[2],x[3],0)]
    for nm in("GO","YA","RA"):
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:m=F[nm].fit(x,c=[0,0,0,1],tl=off);o=(m.maximum,m.params.tolist(),"true short",mp.nstr(search(nm,rows,-6,5,50)[0]-ll(nm,m.params,rows),4))
            except Exception as e:o=type(e).__name__
        print(off,nm,o,"warned" if w else "")
