import json,collections
C=collections.Counter(); T=[0,0,0,0]; D=[]
for k in range(4):
    try: R=json.load(open(f"p_{k}.json"))
    except Exception as e: print(k,e); continue
    print(k,"fits",len(R),"walks",sum(len(r[7]) for r in R))
    for r in R:
        for p,d,o,n in r[7]:
            T[0]+=o[3];T[1]+=n[3];T[2]+=o[4];T[3]+=n[4]; far=o[0]=="interior"==n[0] and abs(o[2][0]-n[2][0])>1e-6*max(1,abs(o[2][0])); C[(d==0,str(o[0]),str(n[0]),"other place" if far else "", "" if o[1]==n[1] else "names")]+=1
            if o[0]!=n[0] or far or o[1]!=n[1]: D.append((k,r[0],r[1],p,d,o[0],o[1],o[2] and round(o[2][0],6),o[3],"->",n[0],n[1],n[2] and round(n[2][0],6),n[3]))
print("points, seconds old/new",T[0],T[1],round(T[2]),round(T[3])); [print(v,k) for k,v in C.most_common()]; [print(*d) for d in D[:40]]
