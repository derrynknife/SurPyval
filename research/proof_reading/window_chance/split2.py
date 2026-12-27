"""The split between the causes, both integrals at 50 digits, which have to add up to 1 - S themselves."""
import sys; exec(open("digits.py").read().split("r=np.random")[0].replace("sys.path.append(sys.argv[1])","sys.path.append(sys.argv[1])"))
def fine(i,spec,x):
    A=[logF_H(*s) for s in spec]; j=1-i; f=lambda L:mp.exp(A[i][1](L)-A[i][0](L)-A[j][0](L)); X=mp.log(x); w=min(1/mp.mpf(s[1][1]) if s[0] in("Weibull","LogLogistic") else mp.mpf(s[1][1]) if s[0]=="LogNormal" else 1/mp.mpf(s[1][0]) for s in spec); W=max(1/mp.mpf(s[1][1]) if s[0] in("Weibull","LogLogistic") else mp.mpf(s[1][1]) if s[0]=="LogNormal" else 1/mp.mpf(s[1][0]) for s in spec)
    pts=[X]+[X-v for v in (mp.mpf("0.1"),1,3,8,20,50,120)]; v=mp.mpf(200)
    while v<W*(45 if spec[i][0]!="LogNormal" else 14): pts.append(X-v); v*=mp.mpf("1.35")
    return mp.quad(f,sorted(pts))
CASES=[([("LogNormal",[2e6,4e6]),("LogNormal",[1.1,.5])],3.),([("LogNormal",[2e6,4e6]),("LogNormal",[-1e6,3e6])],3.),([("LogNormal",[1e4,3e4]),("LogNormal",[-5e3,2e4])],3.),([("LogNormal",[1e3,3e3]),("LogNormal",[-5e2,2e3])],3.),([("Weibull",[23.2,5.98e-19]),("Weibull",[6.3,.294])],1.),([("Weibull",[23.2,1e-6]),("Weibull",[6.3,1e-5])],1.),([("LogLogistic",[1.5,1.5e-6]),("LogLogistic",[.0055,.116])],1.),([("LogLogistic",[1e300,.002]),("LogLogistic",[5.,.004])],1.),([("LogLogistic",[1.5,1.5e-6]),("Weibull",[3.,1e-5])],1.),([("Gamma",[1e-5,1.]),("Weibull",[5.,1.])],2.),([("LogNormal",[1e4,3e4]),("LogLogistic",[5.,1e-4])],2.)]
for spec,x in CASES:
    E=[fine(i,spec,x) for i in (0,1)]; S=1-mp.exp(-sum(logF_H(*s)[0](mp.log(x)) for s in spec)); G=[got(i,spec,x)[0] for i in (0,1)]
    print([ (s[0],[float("%.4g"%v) for v in s[1]]) for s in spec],"exact adds up to",mp.nstr(abs((E[0]+E[1])/S-1),2),"| relative errors",["%.1e"%abs(g/float(e)-1) for g,e in zip(G,E)],"| their sum's","%.1e"%abs(sum(G)/float(S)-1))
