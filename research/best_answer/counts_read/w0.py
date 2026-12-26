import surpyval as sp,warnings
warnings.simplefilter('ignore')
for F in ('Gamma','Weibull','LogNormal'):
    for w in ([1,1,0,1],[1,1,1e-13,1]):
        try: m=sp.PromotionTime(getattr(sp,F)).fit([4,4,5,9],[0,0,0,1],w=w); print(F,w,m.params,m.maximum,m.maximum_exists)
        except Exception as e: print(F,w,type(e).__name__,str(e)[:150])
