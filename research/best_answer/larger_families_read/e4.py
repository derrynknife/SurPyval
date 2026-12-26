# the step "the density is highest at s_1(w) for w < 0", with (1 - x)^(m-1) already replaced by its exponential
import mpmath as mp
mp.mp.dps=40
L=mp.mpf(15); m=1-mp.exp(-L); phi=lambda s:-m*mp.exp(-s)-s
s0=mp.log(m); print('peak of the replaced exponent is at s =',mp.nstr(s0,5),'above its value at 0 by',mp.nstr(phi(s0)-phi(0),5))
M=mp.exp(L); ex=lambda s,M:(M-1)*mp.log(1-mp.exp(-s)/M)-s
print('the law\'s own exponent: slope at 0',mp.nstr(mp.diff(lambda s:ex(s,M),0),5),'(peak there); its value',mp.nstr(ex(mp.mpf(0),M)+1-mp.exp(-L),5),'against the bound at 0')
