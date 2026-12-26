import pickle,numpy as np,collections
D=pickle.load(open("data.pkl","rb"))[0]; N=pickle.load(open("chk2","rb")); O=pickle.load(open("new0","rb"))+[None]*999; B=pickle.load(open("new0b","rb"))
print(len(N)); t=[];C=collections.Counter(); bad=0
for i,q in enumerate(N):
    k=q["Kaplan-Meier"]
    if "check" not in k: continue
    c=k["check"]; t.append((round(c[4],1),i,q["kind"],c[0])); C[c[0]]+=1
    if c[6] is False: print("MOVED",i)
    if c[0]=="ERR": print(i,c[1])
    if c[0]=="beaten":
        print(i,q["kind"],k["max"],c[1],"short" if "stopped short" in c[3] else "other peak")
        if abs(c[5]-k["ll"]-c[1])>1e-5*(1+abs(k["ll"])): print("  params not by")
    if c[0] in("exists","not known"): print(i,q["kind"],c[0],round(c[4],1),c[3][-160:].replace("\n"," "))
    o=B[i-432] if i>=432 else O[i]
    if o:
        oc=o["Kaplan-Meier"].get("check")
        if oc and oc[0]!=c[0]: print("  was",i,oc[0],"now",c[0])
        if oc and oc[2]!=c[2]: print("  exists was",oc[2],"now",c[2],i)
print(C); t.sort(reverse=True); print(t[:10])
