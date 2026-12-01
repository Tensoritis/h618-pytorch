#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
int h618_bn_relu_forward(const float*,const float*,const float*,float,float*,float*,float*,int,int,int,int,int);
int h618_bn_relu_backward(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,int,int,int,int);
int h618_maxpool2_forward(const float*,float*,uint8_t*,int,int,int,int);
int h618_maxpool2_backward(const float*,const uint8_t*,float*,int,int,int,int);
static float rnd(void){return (float)rand()/RAND_MAX*2-1;}
int main(void){ int bad=0,runs=0; srand(3);
 int cf[][4]={{1,3,7,0},{2,5,13,1},{4,8,64,1},{3,6,100,0},{8,16,33,1},{1,1,1,1},{2,4,4096,1}};
 for(size_t t=0;t<sizeof cf/sizeof cf[0];t++){int N=cf[t][0],C=cf[t][1],HW=cf[t][2],relu=cf[t][3]; size_t n=(size_t)N*C*HW;
  float*x=malloc(n*4),*y=malloc(n*4),*dy=malloc(n*4),*dx=malloc(n*4),*g=malloc(C*4),*b=malloc(C*4),*m=malloc(C*4),*is=malloc(C*4),*dg=malloc(C*4),*db=malloc(C*4);
  for(size_t i=0;i<n;i++){x[i]=rnd()*3+0.5f;dy[i]=rnd();} for(int c=0;c<C;c++){g[c]=rnd()+1.5f;b[c]=rnd();}
  for(int th=1;th<=4;th+=3){ int r1=h618_bn_relu_forward(x,g,b,1e-5f,y,m,is,N,C,HW,relu,th), r2=h618_bn_relu_backward(dy,x,y,g,m,is,dx,dg,db,N,C,HW,relu,th);
   double e1=0,e2=0,e3=0,e4=0;
   for(int c=0;c<C;c++){ double s=0,q=0,M=(double)N*HW; for(int k=0;k<N;k++)for(int i=0;i<HW;i++)s+=x[((size_t)k*C+c)*HW+i]; double mu=s/M;
     for(int k=0;k<N;k++)for(int i=0;i<HW;i++){double d=x[((size_t)k*C+c)*HW+i]-mu;q+=d*d;} double inv=1/sqrt(q/M+1e-5);
     double sg=0,sgx=0; for(int k=0;k<N;k++)for(int i=0;i<HW;i++){size_t o=((size_t)k*C+c)*HW+i; double xh=(x[o]-mu)*inv, yy=xh*g[c]+b[c]; if(relu&&yy<=0)yy=0; e1=fmax(e1,fabs(yy-y[o]));
        double gg=dy[o]; if(relu&&!(yy>0))gg=0; sg+=gg; sgx+=gg*xh;}
     e3=fmax(e3,fabs(sg-db[c])); e3=fmax(e3,fabs(sgx-dg[c]));
     for(int k=0;k<N;k++)for(int i=0;i<HW;i++){size_t o=((size_t)k*C+c)*HW+i; double xh=(x[o]-mu)*inv,yy=xh*g[c]+b[c]; double gg=dy[o]; if(relu&&!(yy>0))gg=0;
        double ref=g[c]*inv*(gg-sg/M-xh*sgx/M); e2=fmax(e2,fabs(ref-dx[o]));}
     e4=fmax(e4,fabs(mu-m[c])); }
   int ok=!r1&&!r2&&e1<1e-4&&e2<1e-4&&e3<1e-3&&e4<1e-5; runs++; if(!ok)bad++; printf("%s bn N%d C%d HW%d relu%d th%d  y %.1e dx %.1e dgb %.1e mean %.1e\n",ok?"ok  ":"FAIL",N,C,HW,relu,th,e1,e2,e3,e4);}
  free(x);free(y);free(dy);free(dx);free(g);free(b);free(m);free(is);free(dg);free(db);}
 int pf[][3]={{3,8,8},{5,14,14},{2,15,17},{4,2,2},{6,32,32},{1,9,38}};
 for(size_t t=0;t<sizeof pf/sizeof pf[0];t++){int P=pf[t][0],H=pf[t][1],W=pf[t][2],OH=H/2,OW=W/2; float*x=malloc((size_t)P*H*W*4),*y=malloc((size_t)P*OH*OW*4),*dy=malloc((size_t)P*OH*OW*4),*dx=malloc((size_t)P*H*W*4); uint8_t*ix=malloc((size_t)P*OH*OW);
  for(size_t i=0;i<(size_t)P*H*W;i++)x[i]=(rand()%5==0)?0.f:rnd(); for(size_t i=0;i<(size_t)P*OH*OW;i++)dy[i]=rnd();
  int r1=h618_maxpool2_forward(x,y,ix,P,H,W,4),r2=h618_maxpool2_backward(dy,ix,dx,P,H,W,4); int ok=!r1&&!r2;
  double *dr=calloc((size_t)P*H*W,8);
  for(int p=0;p<P;p++)for(int oy=0;oy<OH;oy++)for(int ox=0;ox<OW;ox++){float m=-1e30f;int id=0;for(int k=0;k<4;k++){float v=x[((size_t)p*H+2*oy+(k>>1))*W+2*ox+(k&1)]; if(v>m){m=v;id=k;}}
    if(y[((size_t)p*OH+oy)*OW+ox]!=m||ix[((size_t)p*OH+oy)*OW+ox]!=id)ok=0; dr[((size_t)p*H+2*oy+(id>>1))*W+2*ox+(id&1)]+=dy[((size_t)p*OH+oy)*OW+ox];}
  for(size_t i=0;i<(size_t)P*H*W;i++)if(fabs(dr[i]-dx[i])>1e-6)ok=0;
  runs++; if(!ok)bad++; printf("%s maxpool P%d %dx%d\n",ok?"ok  ":"FAIL",P,H,W); free(x);free(y);free(dy);free(dx);free(ix);free(dr);}
 printf("%d/%d passed\n",runs-bad,runs); return bad!=0;}
