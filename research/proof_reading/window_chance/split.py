"""The split between the causes, both integrals at 50 digits, which have to add up to 1 - S themselves."""
import sys; exec(open("digits.py").read().split("r=np.random")[0].replace("sys.path.append(sys.argv[1])","sys.path.append(sys.argv[1])"))
def fine(i,spec,x):
    A=[logF_H(*s) for s in spec]; j=1-i; f=lambda L:mp.exp(A[i][1](L)-A[i][0](L)-A[j][0](L)); X=mp.log(x); w=min(1/mp.mpf(s[1][1]) if s[0] in("Weibull","LogLogistic") else mp.mpf(s[1][1]) if s[0]=="LogNormal" else 1/mp.mpf(s[1][0]) for s in spec); W=max(1/mp.mpf(s[1][1]) if s[0] in("Weibull","LogLogistic") else mp.mpf(s[1][1]) if s[0]=="LogNormal" else 1/mp.mpf(s[1][0]) for s in spec)
    pts=[X]+[X-v for v in (mp.mpf("0.1"),1,3,8,20,50,120)]; v=mp.mpf(200)
    while v<W*(45 if spec[i][0]!="LogNormal" else 14): pts.append(X-v); v*=mp.mpf("1.35")
    return mp.quad(f,sorted(pts))
CASES=[([("Weibull",[0.11591327472538067,0.0005881835114710024]),("Gamma",[0.0005636897873295509,8.409368012359469])],0.40369051347084234),
 ([("LogLogistic",[6.814814685451041,0.0008732014118390602]),("Gamma",[0.0010720568628695257,0.7262550793638411])],4.1325177694531945),
 ([("Gamma",[0.004072165536727989,0.04242510060931708]),("Gamma",[0.0005792094622389259,0.1765187841855502])],11.495628081961861),
 ([("Weibull",[5.,.005]),("LogLogistic",[8.,.005])],3.),([("Weibull",[5.,.005]),("LogNormal",[1.,250.])],3.),([("LogNormal",[1.,250.]),("LogNormal",[2.,400.])],3.),([("Weibull",[5.,.01]),("LogLogistic",[8.,.01])],3.),([("LogLogistic",[5.,.0025]),("LogLogistic",[8.,.005])],3.),([("LogNormal",[1.,300.]),("LogLogistic",[8.,.003])],3.),([("LogLogistic",[5.,.0025]),("LogLogistic",[8.,.001])],3.)]
for spec,x in CASES:
    E=[fine(i,spec,x) for i in (0,1)]; S=1-mp.exp(-sum(logF_H(*s)[0](mp.log(x)) for s in spec)); G=[got(i,spec,x)[0] for i in (0,1)]
    print([ (s[0],[float("%.4g"%v) for v in s[1]]) for s in spec],"exact adds up to",mp.nstr(abs((E[0]+E[1])/S-1),2),"| relative errors",["%.1e"%abs(g/float(e)-1) for g,e in zip(G,E)],"| their sum's","%.1e"%abs(sum(G)/float(S)-1))
