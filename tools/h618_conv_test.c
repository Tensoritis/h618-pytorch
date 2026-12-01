#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
int h618conv_forward(const float*,const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int);
int h618conv_backward_input(const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int);
int h618conv_backward_weight(const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int);
int h618dw_forward(const float*,const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int);
int h618dw_backward_input(const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int,int);
int h618dw_backward_weight(const float*,const float*,float*,int,int,int,int,int,int,int,int,int,int,int,int,int);
static float rnd(void){return (float)rand()/RAND_MAX-0.5f;}
int main(void){
  srand(1); int bad=0, runs=0;
  int cfgs[][14]={ /* N Cin H W Cout KH KW sh sw ph pw dh dw */
   {1,3,8,8,4,3,3,1,1,1,1,1,1},{2,5,13,11,13,3,3,1,1,1,1,1,1},{1,16,14,14,24,1,1,1,1,0,0,1,1},
   {2,7,16,16,9,3,3,2,2,1,1,1,1},{1,4,17,15,5,5,5,2,2,2,2,1,1},{1,3,20,20,8,7,7,2,2,3,3,1,1},
   {2,6,9,9,6,3,3,1,1,2,2,2,2},{1,130,6,6,25,3,3,1,1,1,1,1,1},{1,8,12,12,12,3,3,2,2,0,0,1,1},
   {3,2,5,7,3,2,2,1,1,0,0,1,1},{1,9,10,10,14,1,1,2,2,0,0,1,1},{2,3,9,9,5,3,1,1,1,1,0,1,1}};
  int nc=sizeof cfgs/sizeof cfgs[0];
  for(int t=0;t<nc;t++){ int*c=cfgs[t]; int N=c[0],Ci=c[1],H=c[2],W=c[3],Co=c[4],KH=c[5],KW=c[6],sh=c[7],sw=c[8],ph=c[9],pw=c[10],dh=c[11],dw=c[12];
    int OH=(H+2*ph-dh*(KH-1)-1)/sh+1, OW=(W+2*pw-dw*(KW-1)-1)/sw+1;
    size_t nx=(size_t)N*Ci*H*W, nw=(size_t)Co*Ci*KH*KW, ny=(size_t)N*Co*OH*OW;
    float*x=malloc(nx*4),*w=malloc(nw*4),*b=malloc(Co*4),*y=malloc(ny*4),*dy=malloc(ny*4),*dx=malloc(nx*4),*dwt=malloc(nw*4);
    for(size_t i=0;i<nx;i++)x[i]=rnd(); for(size_t i=0;i<nw;i++)w[i]=rnd(); for(int i=0;i<Co;i++)b[i]=rnd(); for(size_t i=0;i<ny;i++)dy[i]=rnd();
    double*yr=calloc(ny,8),*dxr=calloc(nx,8),*dwr=calloc(nw,8);
    for(int n=0;n<N;n++)for(int co=0;co<Co;co++)for(int oy=0;oy<OH;oy++)for(int ox=0;ox<OW;ox++){
      size_t yi=(((size_t)n*Co+co)*OH+oy)*OW+ox; double s=b[co];
      for(int ci=0;ci<Ci;ci++)for(int ky=0;ky<KH;ky++)for(int kx=0;kx<KW;kx++){
        int iy=oy*sh-ph+ky*dh, ix=ox*sw-pw+kx*dw; if(iy<0||iy>=H||ix<0||ix>=W)continue;
        size_t xi=(((size_t)n*Ci+ci)*H+iy)*W+ix, wi=(((size_t)co*Ci+ci)*KH+ky)*KW+kx;
        s+=(double)x[xi]*w[wi]; dxr[xi]+=(double)dy[yi]*w[wi]; dwr[wi]+=(double)dy[yi]*x[xi]; }
      yr[yi]=s; }
    for(int th=1;th<=4;th+=3){
      memset(y,0xff,ny*4); memset(dx,0xff,nx*4); memset(dwt,0xff,nw*4);
      int r1=h618conv_forward(x,w,b,y,N,Ci,H,W,Co,KH,KW,sh,sw,ph,pw,dh,dw,0,th);
      int r2=h618conv_backward_input(dy,w,dx,N,Ci,H,W,Co,KH,KW,sh,sw,ph,pw,dh,dw,OH,OW,th);
      int r3=h618conv_backward_weight(x,dy,dwt,N,Ci,H,W,Co,KH,KW,sh,sw,ph,pw,dh,dw,OH,OW,th);
      double e1=0,e2=0,e3=0; for(size_t i=0;i<ny;i++)e1=fmax(e1,fabs(y[i]-yr[i])); for(size_t i=0;i<nx;i++)e2=fmax(e2,fabs(dx[i]-dxr[i])); for(size_t i=0;i<nw;i++)e3=fmax(e3,fabs(dwt[i]-dwr[i]));
      int ok=(r1==0&&r2==0&&r3==0&&e1<1e-4&&e2<1e-4&&e3<1e-4); runs++; if(!ok)bad++;
      printf("%s cfg%02d th%d N%d Ci%d %dx%d Co%d k%dx%d s%d%d p%d%d d%d%d  rc %d %d %d  err fwd %.1e dx %.1e dw %.1e\n",ok?"ok  ":"FAIL",t,th,N,Ci,H,W,Co,KH,KW,sh,sw,ph,pw,dh,dw,r1,r2,r3,e1,e2,e3);
    }
    free(x);free(w);free(b);free(y);free(dy);free(dx);free(dwt);free(yr);free(dxr);free(dwr);}

  { /* depthwise: N C H W KH KW sh sw ph pw */
    int dcf[][10]={{1,3,8,8,3,3,1,1,1,1},{2,5,13,11,3,3,1,1,1,1},{1,4,16,16,3,3,2,2,1,1},{2,6,17,15,5,5,2,2,2,2},{1,2,9,9,3,3,1,1,0,0},{1,3,21,21,7,7,1,1,3,3},{1,7,10,10,3,3,2,2,0,0},{3,2,5,6,1,1,1,1,0,0},{1,5,28,28,3,3,1,1,1,1},{2,4,31,29,3,3,2,2,1,1}};
    for(size_t t=0;t<sizeof dcf/sizeof dcf[0];t++){ int*c=dcf[t]; int N=c[0],C=c[1],H=c[2],W=c[3],KH=c[4],KW=c[5],sh=c[6],sw=c[7],ph=c[8],pw=c[9];
      int OH=(H+2*ph-KH)/sh+1, OW=(W+2*pw-KW)/sw+1; size_t nx=(size_t)N*C*H*W, nw=(size_t)C*KH*KW, ny=(size_t)N*C*OH*OW;
      float*x=malloc(nx*4),*w=malloc(nw*4),*b=malloc(C*4),*y=malloc(ny*4),*dy=malloc(ny*4),*dx=malloc(nx*4),*dwt=malloc(nw*4);
      for(size_t i=0;i<nx;i++)x[i]=rnd(); for(size_t i=0;i<nw;i++)w[i]=rnd(); for(int i=0;i<C;i++)b[i]=rnd(); for(size_t i=0;i<ny;i++)dy[i]=rnd();
      double*yr=calloc(ny,8),*dxr=calloc(nx,8),*dwr=calloc(nw,8);
      for(int n=0;n<N;n++)for(int ch=0;ch<C;ch++)for(int oy=0;oy<OH;oy++)for(int ox=0;ox<OW;ox++){
        size_t yi=(((size_t)n*C+ch)*OH+oy)*OW+ox; double s=b[ch];
        for(int ky=0;ky<KH;ky++)for(int kx=0;kx<KW;kx++){ int iy=oy*sh-ph+ky, ix=ox*sw-pw+kx; if(iy<0||iy>=H||ix<0||ix>=W)continue;
          size_t xi=(((size_t)n*C+ch)*H+iy)*W+ix, wi=((size_t)ch*KH+ky)*KW+kx; s+=(double)x[xi]*w[wi]; dxr[xi]+=(double)dy[yi]*w[wi]; dwr[wi]+=(double)dy[yi]*x[xi]; }
        yr[yi]=s; }
      for(int th=1;th<=4;th+=3){ memset(y,0xff,ny*4); memset(dx,0xff,nx*4); memset(dwt,0xff,nw*4);
        int r1=h618dw_forward(x,w,b,y,N,C,H,W,KH,KW,sh,sw,ph,pw,0,th), r2=h618dw_backward_input(dy,w,dx,N,C,H,W,KH,KW,sh,sw,ph,pw,OH,OW,th), r3=h618dw_backward_weight(x,dy,dwt,N,C,H,W,KH,KW,sh,sw,ph,pw,OH,OW,th);
        double e1=0,e2=0,e3=0; for(size_t i=0;i<ny;i++)e1=fmax(e1,fabs(y[i]-yr[i])); for(size_t i=0;i<nx;i++)e2=fmax(e2,fabs(dx[i]-dxr[i])); for(size_t i=0;i<nw;i++)e3=fmax(e3,fabs(dwt[i]-dwr[i]));
        int ok=(r1==0&&r2==0&&r3==0&&e1<1e-4&&e2<1e-4&&e3<1e-4); runs++; if(!ok)bad++;
        printf("%s dw%02zu th%d N%d C%d %dx%d k%dx%d s%d p%d  rc %d %d %d  err fwd %.1e dx %.1e dw %.1e\n",ok?"ok  ":"FAIL",t,th,N,C,H,W,KH,KW,sh,ph,r1,r2,r3,e1,e2,e3); }
      free(x);free(w);free(b);free(y);free(dy);free(dx);free(dwt);free(yr);free(dxr);free(dwr);} }
  printf("%d/%d passed\n",runs-bad,runs); return bad!=0;}
