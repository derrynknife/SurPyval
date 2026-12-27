"""One line of nar.py by its key, with the data and every warning."""
import sys,json; key=json.loads(sys.argv[1]); s=open("nar.py").read()
s=s.replace("outn,part,of=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);","part,of=0,1;").replace('seen={tuple(json.loads(l)[0]) for l in open(outn)} if os.path.exists(outn) else set(); out=open(outn,"a")','seen=set()')
s=s.replace("if no%of!=part or key in seen: continue","if list(key)!=WANT: continue\n                    if True:\n                        print(np.asarray(X).tolist(),{a:np.asarray(b).tolist() for a,b in kw.items()},np.ravel(Z).round(3).tolist())")
i=s.index("                    out.write("); s=s[:i]+"                    print(o); [print('  W',q.message) for q in w]; print(round(time.time()-t,1)); sys.exit()\n"
s=s.replace('signal.alarm(120)','signal.alarm(520)')
import os; os.environ.update(SEEDS=str(key[1]),FAMS=key[0],FNS=key[5]); WANT=key; exec(s)
