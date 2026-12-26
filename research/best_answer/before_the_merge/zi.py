import surpyval as sp,warnings
warnings.simplefilter('ignore')
for t,f in {'BG [2,2,0] zi':lambda:sp.BetaGeometric.fit([2,2,0],zi=True),'BG [3,5,0] zi':lambda:sp.BetaGeometric.fit([3,5,0],zi=True),'NB [3,5,0] zi':lambda:sp.NegativeBinomial.fit([3,5,0],zi=True),'PT LogNormal two':lambda:sp.PromotionTime(sp.LogNormal).fit([4.1,6.2]),'PT LogNormal two late':lambda:sp.PromotionTime(sp.LogNormal).fit([4.1,6.2],tl=[0,2])}.items():
    try: m=f(); print(t,m.maximum,m.params)
    except Exception as e: print(t,type(e).__name__,str(e)[:90])
