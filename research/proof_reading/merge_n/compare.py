"""python compare.py DIR: the lines of a merge (mn) beside its parents'."""
import glob,json,sys,collections
def load(t):
    o={}
    for f in glob.glob(f"{sys.argv[1]}/{t}.*.[0-3]"):
        for l in open(f): r=json.loads(l); o[r[0]]=r
    return o
m,a,b=load("mn"),load("pa"),load("ptb"); print(len(m),len(a),len(b))
def near(x,y): return x[1]==y[1] and (x[2]==y[2] or (None not in (x[2],y[2]) and abs(x[2]-y[2])<=1e-6*(1+abs(y[2]))))
n=collections.Counter(); odd=[]
for k in m:
    A,B=near(m[k],a[k]),near(m[k],b[k]); n[k.split()[0] if not k[0].isdigit() else "CR",A,B]+=1
    if not B or (m[k][2] and min(x[k][2] or 9e9 for x in (a,b))<m[k][2]-1e-5): odd.append(k)
for k,v in sorted(n.items()): print(k,"(as ours, as theirs)",v)
for k in odd: print(k,*[f"{x[k][1]}|{x[k][2] if x[k][2] else str(x[k][3])[:70]}|{x[k][4]}s" for x in (m,a,b)],sep="\n    ")
print("seconds",*[round(sum(r[4] for r in x.values())) for x in (m,a,b)])
