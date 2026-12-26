import mpmath as mp
mp.mp.dps=30
a=2;ka=mp.log(3)/mp.log(2)  # F_a(1)=1/4, F_a(2)=1/2
Sa=lambda t:1/(1+(t/mp.mpf(2))**ka) if t>0 else mp.mpf(1)
fa=lambda t:(ka/2)*(t/mp.mpf(2))**(ka-1)*Sa(t)**2
for k in (5,10,50,1000,100000):
    Sb=lambda t:1/(1+(t/mp.mpf(2))**k); fb=lambda t:(mp.mpf(k)/2)*(t/mp.mpf(2))**(k-1)*Sb(t)**2
    y=lambda g,l,h:mp.quad(lambda z:g(2*mp.e**(z/k))*2*mp.e**(z/k)/k,[max(k*mp.log(mp.mpf(l)/2),-400) if l else -400]+[p for p in range(-60,61,5) if k*mp.log(mp.mpf(l)/2 if l else mp.mpf('1e-300'))<p<k*mp.log(mp.mpf(h)/2)]+[min(k*mp.log(mp.mpf(h)/2),400)])
    qb=lambda l,h:y(lambda t:fb(t)*Sa(t),l,h)
    # a's: S_a S_b differences less b's
    G=lambda t:Sa(t)*Sb(t)
    c=[1-G(1)-qb(0,1),G(1)-G(2)-qb(1,2),qb(1,2),qb(2,3)]
    print(k,mp.nstr(sum(map(mp.log,c)),12))
print("limit",mp.nstr(4*mp.log(mp.mpf(1)/4),12))
