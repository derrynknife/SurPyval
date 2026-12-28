// Upper bounds of a two-Weibull mixture's log-likelihood over boxes. y = log age, q = b exp(z - e^z), z = b (y - a).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NM 128
typedef struct {double a0,a1,b0,b1;} Box;
typedef struct {Box k[2];} Pair;
static double psi(double z){return z-exp(z);}
static void crude(const Box*B,const double*y,int n,double*U){
  for(int i=0;i<n;i++){double c[4]={B->b0*(y[i]-B->a0),B->b0*(y[i]-B->a1),B->b1*(y[i]-B->a0),B->b1*(y[i]-B->a1)};
    double lo=c[0],hi=c[0];for(int k=1;k<4;k++){if(c[k]<lo)lo=c[k];if(c[k]>hi)hi=c[k];}
    double z=lo>0?lo:(hi<0?hi:0);U[i]=B->b1*exp(psi(z))+1e-300;}}
static double dual(const double*p,const double*q,int n,double w){ // bound for every weight
  double L=0,g=0,h=0;for(int i=0;i<n;i++){double m=w*p[i]+(1-w)*q[i];L+=log(m);g+=p[i]/m;h+=q[i]/m;}
  return L-n+(g>h?g:h);}
static double weight(const double*p,const double*q,int n){double w=.5;
  for(int it=0;it<25;it++){double g=0,h=0;for(int i=0;i<n;i++){double m=w*p[i]+(1-w)*q[i],d=(p[i]-q[i])/m;g+=d;h+=d*d;}
    double s=g/(h+1e-300),v=w+s;if(v<1e-9)v=w*.1;if(v>1-1e-9)v=1-(1-w)*.1;if(fabs(v-w)<1e-6){w=v;break;}w=v;}return w;}
long bb(const double*y,int n,double best,double eps,const double*dom,long maxn,double*out){
  long cap=1<<20,top=0,seen=0,byc=0;Pair*st=malloc(cap*sizeof(Pair));
  Box D={dom[0],dom[1],dom[2],dom[3]};st[top].k[0]=D;st[top++].k[1]=D;double worst=-1e300;
  double U[2][NM],P[2][4][NM];
  while(top){Pair p=st[--top];if(++seen>maxn){out[0]=top;free(st);return -seen;}
    if(p.k[0].a0>p.k[1].a1)continue;
    for(int c=0;c<2;c++)crude(&p.k[c],y,n,U[c]);
    double w=weight(U[0],U[1],n);if(dual(U[0],U[1],n,w)<=best+eps){byc++;continue;}
    double wid[2][2];int fine=1;
    for(int c=0;c<2;c++){Box*B=&p.k[c];wid[c][0]=sqrt(B->b0*B->b1)*(B->a1-B->a0);if(wid[c][0]>1e6||B->b0<1e-6)wid[c][0]=fmin(1e6,B->b1*(B->a1-B->a0));
      wid[c][1]=log(B->b1/B->b0);if(wid[c][0]>1.5||wid[c][1]>1.)fine=0;}
    if(fine){ // log q is concave in (b, c = a b): below its tangent plane; the sum is then convex, highest at a corner
      double ct[2][NM];
      for(int c=0;c<2;c++){Box*B=&p.k[c];double b=.5*(B->b0+B->b1),a=.5*(B->a0+B->a1),cc=a*b;
        for(int i=0;i<n;i++){double z=b*y[i]-cc,e=exp(z),l=log(b)+z-e,gb=1/b+y[i]*(1-e),gc=-(1-e);ct[c][i]=exp(l);
          for(int v=0;v<4;v++){double bb_=v&1?B->b1:B->b0,aa=v&2?B->a1:B->a0;P[c][v][i]=exp(l+gb*(bb_-b)+gc*(aa*bb_-cc))+1e-300;}}}
      double wc=weight(ct[0],ct[1],n),m=-1e300;
      for(int v=0;v<4&&m<=best+eps;v++)for(int u=0;u<4;u++){double d=dual(P[0][v],P[1][u],n,wc);if(d>best+eps)d=dual(P[0][v],P[1][u],n,weight(P[0][v],P[1][u],n));if(d>m)m=d;if(m>best+eps)break;}
      if(m<=best+eps){if(m>worst)worst=m;continue;}}
    int c=0,d=0;double mx=-1;for(int i=0;i<2;i++)for(int j=0;j<2;j++){double t=wid[i][j]*(j?1.2:1.);if(t>mx){mx=t;c=i;d=j;}}
    if(top+2>=cap){cap*=2;st=realloc(st,cap*sizeof(Pair));}
    Pair q=p;Box*B=&p.k[c],*C=&q.k[c];
    if(d==0){double t=.5*(B->a0+B->a1);B->a1=t;C->a0=t;}else{double t=sqrt(B->b0*B->b1);B->b1=t;C->b0=t;}
    st[top++]=p;st[top++]=q;}
  out[0]=0;out[1]=worst;out[2]=byc;free(st);return seen;}
