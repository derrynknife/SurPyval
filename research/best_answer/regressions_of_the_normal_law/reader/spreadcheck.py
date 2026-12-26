import numpy as np,mpmath as mp
mp.mp.dps=50
b=lambda x:mp.exp(-x*x/2) if abs(x)<mp.inf else mp.mpf(0); A=lambda x:mp.sqrt(mp.pi/2)*mp.erfc(-x/mp.sqrt(2)) if x<mp.inf else mp.sqrt(2*mp.pi); sd=lambda x:x*b(x) if abs(x)<mp.inf else mp.mpf(0)
S=lambda a,c:1+(sd(a)-sd(c))/(A(c)-A(a))-((b(a)-b(c))/(A(c)-A(a)))**2
w=0
for a,c in ((-1,2),(0,mp.inf),(-mp.inf,1),(-mp.inf,mp.inf),(1,1.3),(-3,-1)):
    a,c=mp.mpf(a),mp.mpf(c); P=mp.quad(b,[a,c]); m=mp.quad(lambda x:x*b(x),[a,c])/P; v=mp.quad(lambda x:(x-m)**2*b(x),[a,c])/P; w=max(w,abs(v-S(a,c)))
print("spread is the variance, off by",mp.nstr(w,3))
