exec(open("../wt/cliff.py").read().split("for k in (3.")[0])
k=1e6; C=Counter(); exs=[]
for u0 in np.linspace(-30,-10,6001):
    f=lambda p:0.1*p[0]+anp.exp(anp.minimum(-k*(p[0]+40.3),600.))
    o,n=walk(O,f,[u0]),walk(N,f,[u0]); C[(o[0],"->",n[0])]+=1
    if o[0]!=n[0]: exs.append((round(u0,4),o,n))
print(dict(C),exs[:4])
