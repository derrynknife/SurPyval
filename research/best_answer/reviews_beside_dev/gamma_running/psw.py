from arbj import *
ctx.prec=90; d=json.load(open("rec_small.json")); ok=pc=0; bad=[]
for r in d["psi"]:
    b=r[1:]; phi=lambda x:-np.expm1(-x)/x
    if b[0]<=0 or b[2]<=0 or b[4]<=0 or b[1]*phi(b[0])*b[5]>.75: continue
    if ok+len(bad)==40: break
    c=cover(Psi,b,0,18)
    if c: ok+=1; pc+=c[0]
    else: bad.append(r)
print("Psi whole boxes",ok,"not",bad[:3],len(bad),"pieces",pc)
