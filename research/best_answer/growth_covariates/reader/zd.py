import surpyval as sp, traceback, warnings, gbase, sys
warnings.simplefilter("ignore")
sh,x,i,c,tl,z,m=gbase.data(44); print(list(x),list(i),list(c),list(z))
try: f=sp.ProportionalIntensityNHPP.fit(x,z[i][:,None],i=i,c=c,baseline=sp.MusaOkumoto); print(f.maximum,f.params,f.neg_ll)
except Exception: print(traceback.format_exc()[-420:])
for M in (0,20,100):
    try: f=sp.ProportionalIntensityNHPP.fit(x,(z[i]-300+M)[:,None],i=i,c=c,baseline=sp.MusaOkumoto); print(M,f.maximum,f.params)
    except Exception as e: print(M,type(e).__name__,str(e)[:100])
