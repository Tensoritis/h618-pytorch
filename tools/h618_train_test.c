/* correctness of csrc/h618_train.c against double-precision references */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
int h618_ln_forward(const float*,const float*,const float*,float,float*,float*,float*,int,int,int);
int h618_ln_backward(const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,int,int);
int h618_ce_forward_backward(const float*,const int64_t*,float*,double*,int,int,int,int);
int h618_act_forward(const float*,float*,long long,int,int);
int h618_act_backward(const float*,const float*,float*,long long,int,int);
int h618_gap_forward(const float*,float*,int,int,int);
int h618_gap_backward(const float*,float*,int,int,int);
static float rnd(void){return (float)rand()/RAND_MAX*2-1;}
static int bad=0,runs=0;
static void report(const char*n,int ok,double e){runs++;if(!ok)bad++;printf("%s %-34s err %.2e\n",ok?"ok  ":"FAIL",n,e);}
static double gelu_e(double x){return 0.5*x*(1+erf(x/sqrt(2.)));}
static double gelu_t(double x){return 0.5*x*(1+tanh(0.7978845608028654*(x+0.044715*x*x*x)));}
static double silu_(double x){return x/(1+exp(-x));}
int main(void){srand(5);
 /* layer norm */
 int lc[][2]={{1,7},{5,64},{9,100},{4,768},{3,3}};
 for(size_t t=0;t<5;t++)for(int th=1;th<=4;th+=3){int R=lc[t][0],D=lc[t][1];size_t n=(size_t)R*D;
  float*x=malloc(n*4),*y=malloc(n*4),*dy=malloc(n*4),*dx=malloc(n*4),*w=malloc(D*4),*b=malloc(D*4),*dw=malloc(D*4),*db=malloc(D*4),*m=malloc(R*4),*rs=malloc(R*4);
  for(size_t i=0;i<n;i++){x[i]=rnd()*2+.3f;dy[i]=rnd();}for(int i=0;i<D;i++){w[i]=rnd()+1.5f;b[i]=rnd();}
  int r1=h618_ln_forward(x,w,b,1e-5f,y,m,rs,R,D,th),r2=h618_ln_backward(dy,x,w,m,rs,dx,dw,db,R,D,th);double e1=0,e2=0,e3=0;
  double*dwr=calloc(D,8),*dbr=calloc(D,8);
  for(int r=0;r<R;r++){double s=0,q=0;for(int i=0;i<D;i++)s+=x[(size_t)r*D+i];double mu=s/D;for(int i=0;i<D;i++){double d=x[(size_t)r*D+i]-mu;q+=d*d;}double inv=1/sqrt(q/D+1e-5);
   double s1=0,s2=0;for(int i=0;i<D;i++){size_t o=(size_t)r*D+i;double xh=(x[o]-mu)*inv;e1=fmax(e1,fabs(xh*w[i]+b[i]-y[o]));double gw=dy[o]*w[i];s1+=gw;s2+=gw*xh;dwr[i]+=dy[o]*xh;dbr[i]+=dy[o];}
   for(int i=0;i<D;i++){size_t o=(size_t)r*D+i;double xh=(x[o]-mu)*inv;e2=fmax(e2,fabs(inv*(dy[o]*w[i]-s1/D-xh*s2/D)-dx[o]));}}
  for(int i=0;i<D;i++){e3=fmax(e3,fabs(dwr[i]-dw[i]));e3=fmax(e3,fabs(dbr[i]-db[i]));}
  char nm[64];snprintf(nm,64,"layernorm R%d D%d th%d",R,D,th);report(nm,!r1&&!r2&&e1<1e-4&&e2<1e-4&&e3<1e-3,fmax(e1,fmax(e2,e3)));
  free(x);free(y);free(dy);free(dx);free(w);free(b);free(dw);free(db);free(m);free(rs);free(dwr);free(dbr);}
 /* cross entropy */
 int cc[][2]={{1,5},{6,10},{8,1000},{3,33},{4,32000}};
 for(size_t t=0;t<5;t++)for(int th=1;th<=4;th+=3){int B=cc[t][0],V=cc[t][1];size_t n=(size_t)B*V;float*z=malloc(n*4),*d=malloc(n*4);int64_t*lab=malloc(B*8);
  for(size_t i=0;i<n;i++)z[i]=rnd()*8;for(int r=0;r<B;r++)lab[r]=(r==1&&B>2)?-100:rand()%V;double loss;
  int rc=h618_ce_forward_backward(z,lab,d,&loss,B,V,-100,th);int cnt=0;for(int r=0;r<B;r++)if(lab[r]!=-100)cnt++;double lr=0,e=0;
  for(int r=0;r<B;r++){if(lab[r]==-100){for(int i=0;i<V;i++)e=fmax(e,fabs(d[(size_t)r*V+i]));continue;}double mx=-1e30;for(int i=0;i<V;i++)mx=fmax(mx,z[(size_t)r*V+i]);double se=0;for(int i=0;i<V;i++)se+=exp(z[(size_t)r*V+i]-mx);
   lr+=mx+log(se)-z[(size_t)r*V+lab[r]];for(int i=0;i<V;i++){double p=exp(z[(size_t)r*V+i]-mx)/se-(i==lab[r]);e=fmax(e,fabs(p/cnt-d[(size_t)r*V+i]));}}
  e=fmax(e,fabs(lr/cnt-loss));char nm[64];snprintf(nm,64,"cross-entropy B%d V%d th%d",B,V,th);report(nm,!rc&&e<2e-6,e);free(z);free(d);free(lab);}
 /* activations */
 const char*an[]={"silu","gelu-erf","gelu-tanh"};
 for(int kind=0;kind<3;kind++){long long n=10007;float*x=malloc(n*4),*y=malloc(n*4),*g=malloc(n*4),*dx=malloc(n*4);for(long long i=0;i<n;i++){x[i]=rnd()*6;g[i]=rnd();}
  x[0]=0;x[1]=-30;x[2]=30;int r1=h618_act_forward(x,y,n,kind,4),r2=h618_act_backward(g,x,dx,n,kind,4);double e1=0,e2=0;
  for(long long i=0;i<n;i++){double xv=x[i],f=kind==0?silu_(xv):kind==1?gelu_e(xv):gelu_t(xv),h=1e-4*fmax(1,fabs(xv));
   double (*fn)(double)=kind==0?silu_:kind==1?gelu_e:gelu_t;double df=(fn(xv+h)-fn(xv-h))/(2*h);e1=fmax(e1,fabs(f-y[i]));e2=fmax(e2,fabs(df*g[i]-dx[i]));}
  char nm[64];snprintf(nm,64,"%s fwd/bwd",an[kind]);report(nm,!r1&&!r2&&e1<2e-6&&e2<5e-5,fmax(e1,e2));free(x);free(y);free(g);free(dx);}
 /* gap */
 {int P=7,HW=50;float*x=malloc(P*HW*4),*y=malloc(P*4),*d=malloc(P*HW*4),*g=malloc(P*4);for(int i=0;i<P*HW;i++)x[i]=rnd();for(int i=0;i<P;i++)g[i]=rnd();
  int r1=h618_gap_forward(x,y,P,HW,4),r2=h618_gap_backward(g,d,P,HW,4);double e=0;for(int p=0;p<P;p++){double s=0;for(int i=0;i<HW;i++)s+=x[p*HW+i];e=fmax(e,fabs(s/HW-y[p]));for(int i=0;i<HW;i++)e=fmax(e,fabs(g[p]/HW-d[p*HW+i]));}
  report("global avg pool",!r1&&!r2&&e<1e-6,e);}
 printf("%d/%d passed\n",runs-bad,runs);return bad!=0;}
