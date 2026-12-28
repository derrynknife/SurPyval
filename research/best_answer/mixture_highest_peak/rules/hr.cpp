// ../search/hp.cpp with a least weight for each part (dom[2]) and the count of failures in a window (the statement in README.md). No allowance for rounding: not a proof.
// boxes over (log b, a) of two parts and a range of the first weight; exact failures, counts 1, y sorted and different
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
using namespace std;
struct Box{double B[2][2],A[2][2],w[2];};   // B: log b
static const double ZL=-1.35,ZH=0.8066,CC=3.7;
static double psi(double z){return z-exp(min(z,700.));}
static void rz(double z0,double z1,double&lo,double&hi){double a=psi(z0),b=psi(z1);lo=min(a,b);hi=(z0<=0&&z1>=0)?-1:max(a,b);}
struct I{double l,h;};
static I mul(I a,I b){double p=a.l*b.l,q=a.l*b.h,r=a.h*b.l,s=a.h*b.h;return{min(min(p,q),min(r,s)),max(max(p,q),max(r,s))};}
static I add(I a,I b){return{a.l+b.l,a.h+b.h};} static I sc(double m,I a){return m>=0?I{m*a.l,m*a.h}:I{m*a.h,m*a.l};}
static I sq(I a){double u=a.l*a.l,v=a.h*a.h;return{(a.l<=0&&a.h>=0)?0:min(u,v),max(u,v)};}
extern "C" long hp(const double*y,int N,double top,const double*dom,long maxn,double*out){
  // out: 0 left, 1 by limit, 2 by height, 3 by slope, 4 by curvature, 5.. a stuck box
  vector<double> gap(N); for(int i=0;i<N;i++)gap[i]=min(i?y[i]-y[i-1]:1e300,i<N-1?y[i+1]-y[i]:1e300);
  vector<Box> st; Box b0; for(int k=0;k<2;k++){b0.B[k][0]=dom[0];b0.B[k][1]=dom[1];b0.A[k][0]=y[0];b0.A[k][1]=y[N-1];} b0.w[0]=dom[2];b0.w[1]=1-dom[2]; double KK[6]={1.55,2.1,3.1,4.1,5.1,8},Zl[6],Zh[6]; for(int q=0;q<6;q++){double l=-60,h=0;for(int t=0;t<80;t++){double m=.5*(l+h);if(m*(exp(m)-1)>KK[q])l=m;else h=m;}Zl[q]=l;l=0;h=10;for(int t=0;t<80;t++){double m=.5*(l+h);if(m*(exp(m)-1)>KK[q])h=m;else l=m;}Zh[q]=h;} st.push_back(b0);
  vector<double> L[2],q[2][4],m(N); vector<I> lp[2],Z[2]; for(int k=0;k<2;k++){lp[k].resize(N);Z[k].resize(N);for(int c=0;c<4;c++)q[k][c].resize(N);L[k].resize(N);}
  long n=0; for(int i=0;i<12;i++)out[i]=0;
  while(!st.empty()){ if(++n>maxn){out[0]=st.size();Box x=st.back();double*o=out+5;*o++=x.B[0][0];*o++=x.A[0][0];*o++=x.B[1][0];*o++=x.A[1][0];*o++=x.w[0];return -n;}
    Box x=st.back(); st.pop_back(); bool gone=false;
    if(x.B[0][1]<=x.B[1][0]) {continue;}                       // the first part is the steeper
    double b[2][2]; for(int k=0;k<2;k++)for(int e=0;e<2;e++)b[k][e]=exp(x.B[k][e]);
    for(int k=0;k<2&&!gone;k++){ bool any=false,neg=false,pos=false;
      for(int i=0;i<N;i++){double u=y[i]-x.A[k][1],v=y[i]-x.A[k][0]; I z=mul({b[k][0],b[k][1]},{u,v}); Z[k][i]=z; if(z.h>=ZL&&z.l<=ZH&&b[k][0]*gap[i]<CC)any=true;}
      if(!any)gone=true; if(dom[2]>0){double W=N*(k?1-x.w[1]:x.w[0]);for(int q=0;q<6&&!gone;q++){int cnt=0;for(int i=0;i<N;i++)cnt+=Z[k][i].h>=Zl[q]&&Z[k][i].l<=Zh[q];if(cnt<=W*(1-1/KK[q])-1e-9)gone=true;}} }
    if(gone){out[1]++;continue;}
    // height
    double cb[2],ca[2]; for(int k=0;k<2;k++){cb[k]=.5*(b[k][0]+b[k][1]);ca[k]=.5*(x.A[k][0]+x.A[k][1]);
      double lb=log(cb[k]),c=cb[k]*ca[k]; for(int i=0;i<N;i++){double z=cb[k]*y[i]-c,e=exp(min(z,700.)); L[k][i]=lb+z-e;
        for(int c4=0;c4<4;c4++){double bb=b[k][c4&1],cc=bb*x.A[k][c4>>1]; double t=lb+(bb-cb[k])/cb[k]+z-e+(1-e)*((bb-cb[k])*y[i]-(cc-c));
          // a second bound: the law's own highest on the box
          q[k][c4][i]=t;} double lo,hi; rz(Z[k][i].l,Z[k][i].h,lo,hi); lp[k][i]={x.B[k][0]+lo,x.B[k][1]+hi};}}
    double w=.5*(x.w[0]+x.w[1]); for(int it=0;it<6;it++){double s=0;for(int i=0;i<N;i++){double d=L[1][i]-L[0][i];s+=1/(1+(1-w)/w*exp(min(d,700.)));}w=min(max(s/N,max(x.w[0],1e-9)),min(x.w[1],1-1e-9));}
    double lw=log(w),lv=log1p(-w),S=0; for(int i=0;i<N;i++){double a=lw+L[0][i],c=lv+L[1][i],M=max(a,c);m[i]=M+log1p(exp(min(a,c)-M));S+=m[i];}
    bool big=false; for(int c=0;c<4;c++)for(int i=0;i<N;i++)if(q[0][c][i]-m[i]>500||q[1][c][i]-m[i]>500)big=true;
    double s0[4],s1[4]; for(int c=0;c<4;c++){s0[c]=s1[c]=0;for(int i=0;i<N;i++){s0[c]+=exp(min(q[0][c][i]-m[i],600.));s1[c]+=exp(min(q[1][c][i]-m[i],600.));}}
    double g0=*max_element(s0,s0+4),g1=*max_element(s1,s1+4); double U=S-N+max(x.w[0]*g0+(1-x.w[0])*g1,x.w[1]*g0+(1-x.w[1])*g1);
    if(big)U=1e300;
    { double v=0; for(int i=0;i<N;i++){double a=x.w[1]*exp(min(lp[0][i].h,600.))+(1-x.w[0])*exp(min(lp[1][i].h,600.));v+=log(a);} U=min(U,v);}
    if(U<=top){out[2]++;continue;}
    // no peak: slopes and curvature.  share over weight of part k: rho=phi_k/f ; r=w_k rho
    double W[2][2]={{x.w[0],x.w[1]},{1-x.w[1],1-x.w[0]}};
    I sw={0,0}; vector<char> dead[2]; dead[0].resize(N);dead[1].resize(N); vector<I> rho[2]; rho[0].resize(N);rho[1].resize(N);
    for(int i=0;i<N;i++){ for(int k=0;k<2;k++){int j=1-k; // phi_k/(w_k phi_k+w_j phi_j)=1/(w_k+w_j e^{lj-lk})
        double dl=lp[j][i].l-lp[k][i].h,dh=lp[j][i].h-lp[k][i].l; double el=exp(min(dl,600.)),eh=exp(min(dh,600.));
        dead[k][i]=dl>100&&W[k][1]<.999; double hi=1/min(W[k][0]+(1-W[k][0])*el,W[k][1]+(1-W[k][1])*el),lo=1/max(W[k][0]+(1-W[k][0])*eh,W[k][1]+(1-W[k][1])*eh); if(dh>600)lo=0; rho[k][i]={lo,hi};}
      double dl=lp[1][i].l-lp[0][i].h,dh=lp[1][i].h-lp[0][i].l; // (phi1-phi2)/f falls with d
      auto G=[&](double e,double ww){return (1-e)/(ww+(1-ww)*e);}; double el=exp(min(dl,600.)),eh=exp(min(dh,600.));
      double a0=G(el,x.w[0]),a1=G(el,x.w[1]),c0=G(eh,x.w[0]),c1=G(eh,x.w[1]); sw.l+=min(c0,c1);sw.h+=max(a0,a1);}
    if(sw.l>0||sw.h<0){out[3]++;continue;}
    for(int k=0;k<2&&!gone;k++){ int p=0;double best=1e300;for(int i=0;i<N;i++){double z=fabs(cb[k]*(y[i]-ca[k]));if(z<best){best=z;p=i;}}
      I s1={0,0},s2={0,0}; vector<I> d1(N),h1(N),h2(N); I bb={b[k][0],b[k][1]}; double c1=0,c2=0,g11=0,g12=0,g22=0,Q=0;
      for(int i=0;i<N;i++){ I z=Z[k][i],e={exp(min(z.l,600.)),exp(min(z.h,600.))}; d1[i]={1-e.h,1-e.l}; double dy=y[i]-y[p]; I t=sc(dy,bb);
        h1[i]=add({1,1},mul(t,d1[i])); I te=mul(sq(t),e); I a=mul(t,d1[i]); h2[i]={a.l-te.h,a.h-te.l};
        I r=rho[k][i]; if(dead[k][i]){s1=add(s1,{-1e-20,1e-20});s2=add(s2,{-1e-20,1e-20});continue;} s1=add(s1,mul(r,d1[i])); s2=add(s2,mul(r,h1[i])); }
      if(s1.l>0||s1.h<0||s2.l>0||s2.h<0){gone=true;out[3]++;break;}
    }
    if(gone)continue;
    // curvature: along a direction v=(eta, beta1, c1, beta2, c2) fixed on the box, plus multiples of the slopes (0 at a peak)
    { int p[2]; for(int k=0;k<2;k++){double best=1e300;for(int i=0;i<N;i++){double z=fabs(cb[k]*(y[i]-ca[k]));if(z<best){best=z;p[k]=i;}}}
      double wc=.5*(x.w[0]+x.w[1]); double lw2=log(max(wc,1e-12)),lv2=log(max(1-wc,1e-12));
      double Hm[5][5]={{0}}; vector<double> rc(N); vector<array<double,2>> uc(N),tc(N),xc(N); 
      for(int i=0;i<N;i++){double d=(lv2+L[1][i])-(lw2+L[0][i]); double r=1/(1+exp(min(max(d,-600.),600.))); rc[i]=r; double hh[5]; for(int k=0;k<2;k++){double z=cb[k]*(y[i]-ca[k]),e=exp(min(z,50.)),t=cb[k]*(y[i]-y[p[k]]);uc[i][k]=1-e;tc[i][k]=t;xc[i][k]=e; double rk=k?1-r:r; 
          hh[1+2*k]=1+t*(1-e);hh[2+2*k]=-(1-e); Hm[1+2*k][1+2*k]+=rk*(t*(1-e)-t*t*e);Hm[1+2*k][2+2*k]+=rk*t*e;Hm[2+2*k][1+2*k]+=rk*t*e;Hm[2+2*k][2+2*k]-=rk*e;}
        double g[5]={1,hh[1],hh[2],-hh[3],-hh[4]}; for(int a=0;a<5;a++)for(int c=0;c<5;c++)Hm[a][c]+=r*(1-r)*g[a]*g[c]; } Hm[0][0]-=N*wc*(1-wc);
      for(int ty=0;ty<3&&!gone;ty++){ // 0: all five; 1,2: one part alone, over its weight
        double v[5]={1,.7,.3,.9,-.4}; if(ty){double a=v[2*ty-1],c=v[2*ty];for(int e=0;e<5;e++)v[e]=0;v[2*ty-1]=a;v[2*ty]=c;}
        double M=0;for(int a=0;a<5;a++){double q=0;for(int c=0;c<5;c++)q+=fabs(Hm[a][c]);M=max(M,q);} 
        for(int it=0;it<40;it++){double u[5],nn=0;for(int a=0;a<5;a++){u[a]=M*v[a];for(int c=0;c<5;c++)u[a]+=Hm[a][c]*v[c];if(ty&&a!=2*ty-1&&a!=2*ty)u[a]=0;nn+=u[a]*u[a];}nn=sqrt(nn)+1e-300;for(int a=0;a<5;a++)v[a]=u[a]/nn;}
        double mu[5]={0,0,0,0,0};
        for(int tr=0;tr<2&&!gone;tr++){ double sum=0; if(ty==0){double a=x.w[0]*(1-x.w[0]),c=x.w[1]*(1-x.w[1]);double hi=(x.w[0]<=.5&&x.w[1]>=.5)?.25:max(a,c);sum-=N*hi*v[0]*v[0]; double m0=mu[0]; sum-=N*(m0>=0?m0*x.w[1]:m0*x.w[0]);}
          for(int i=0;i<N;i++){ I h1[2],h2[2],AA[2]; for(int k=0;k<2;k++){ I z=Z[k][i],e={exp(min(z.l,600.)),exp(min(z.h,600.))},d={1-e.h,1-e.l},t=sc(y[i]-y[p[k]],{b[k][0],b[k][1]}); double vb=v[1+2*k],vc=v[2+2*k];
              // h'=vb + (vb t - vc) d ; h''= vb^2 t d - (vb t - vc)^2 e
              I g=add(sc(vb,t),{-vc,-vc}); h1[k]=add({vb,vb},mul(g,d)); I a=sc(vb*vb,mul(t,d)),f=mul(sq(g),e); h2[k]={a.l-f.h,a.h-f.l};
              double mb=mu[1+2*k],mc=mu[2+2*k]; I gm=add(sc(mb,t),{-mc,-mc}); AA[k]=add(h2[k],add({mb,mb},mul(gm,d))); }
            if(ty&&dead[ty-1][i]){sum-=1e-20;continue;}
            if(ty==0&&(dead[0][i]||dead[1][i])){int j=dead[0][i]?1:0; if(dead[0][i]&&dead[1][i])sum=-1e300; else {if(j==0)AA[0]=add(AA[0],{mu[0],mu[0]}); sum+=AA[j].l-1e-20; continue;}}
            if(ty==0){ AA[0]=add(AA[0],{mu[0],mu[0]}); I D=sq(add(add(h1[0],{v[0],v[0]}),sc(-1,h1[1]))); double rl=rho[0][i].l*x.w[0],rh=min(1.,rho[0][i].h*x.w[1]); auto T=[&](double r){return r*AA[0].l+(1-r)*AA[1].l+r*(1-r)*D.l;}; sum+=min(T(rl),T(rh)); }
            else {int k=ty-1; I H=sq(h1[k]); double A=AA[k].l+H.l,B=AA[k].l; double wk=W[k][1]; // r(h''+mu) + r(1-w r)h'^2, r=phi/f
              auto T=[&](double r){return r*B+r*max(0.,1-wk*r)*H.l;}; (void)A; double rl=rho[k][i].l,rh=rho[k][i].h; double tm=min(T(rl),T(rh)); if(rl<1/wk&&rh>1/wk)tm=min(tm,T(1/wk)); sum+=tm; } }
          if(sum>0){gone=true;out[4]++;break;}
          if(tr==0){ double G[5]={-N*wc,0,0,0,0},X[5][6]={{0}}; for(int i=0;i<N;i++){double s[5],r=rc[i],qv=0,hd[2]; s[0]=ty?0:r; for(int k=0;k<2;k++){double rk=k?1-r:r,d=uc[i][k],t=tc[i][k],e=xc[i][k];s[1+2*k]=rk*(1+t*d);s[2+2*k]=-rk*d;double vb=v[1+2*k],vc=v[2+2*k],g=vb*t-vc;hd[k]=vb+g*d;qv+=rk*(vb*vb*t*d-g*g*e);} if(ty)for(int a=0;a<5;a++)if(a!=2*ty-1&&a!=2*ty)s[a]=0;
                qv+=r*(1-r)*pow(hd[0]+v[0]-hd[1],2); for(int a=0;a<5;a++)G[a]+=s[a]; double g=1; for(int a=0;a<5;a++){for(int c=0;c<5;c++)X[a][c]+=g*s[a]*s[c];X[a][5]-=g*s[a]*qv;}}
            for(int a=0;a<5;a++)X[a][a]+=1e-6*N; for(int a=0;a<5;a++){double pv=X[a][a];for(int c=a;c<6;c++)X[a][c]/=pv;for(int e=0;e<5;e++)if(e!=a){double f=X[e][a];for(int c=a;c<6;c++)X[e][c]-=f*X[a][c];}} for(int a=0;a<5;a++)mu[a]=X[a][5];}
        } } }
    if(gone)continue;
    double wd[5]={2*(x.B[0][1]-x.B[0][0]),(x.A[0][1]-x.A[0][0])*cb[0],2*(x.B[1][1]-x.B[1][0]),(x.A[1][1]-x.A[1][0])*cb[1],1.5*(x.w[1]-x.w[0])};
    int j=max_element(wd,wd+5)-wd; Box u=x,v=x; double *lo,*hi,*lo2; if(j<4){int k=j/2;double*P=(j%2)?x.A[k]:x.B[k];double mid=.5*(P[0]+P[1]);if(j%2){u.A[k][1]=mid;v.A[k][0]=mid;}else{u.B[k][1]=mid;v.B[k][0]=mid;}}else{double mid=.5*(x.w[0]+x.w[1]);u.w[1]=mid;v.w[0]=mid;}
    st.push_back(u);st.push_back(v);
  } out[0]=0;return n;}
