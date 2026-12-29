// exact limits + certificate-directed order.  g++ -O3 -march=native -shared -fPIC eng.cpp -o eng6.so
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <random>
#include <set>
using namespace std; typedef signed char i8; const double INF=1e15;
struct Ed{int a,b;double v;int l,k;};
struct Auto{int S; vector<Ed> E[48]; vector<double> st,en; vector<int> el,ek;};
static int sym(int pr,int po,int tr,int to,int u){return ((pr*8+po*4+tr*2+to)*3)+(u+1);}
// false time (at) and false events (af); phases: 0 free,1..PRE before,E,post
static Auto falseA(int PRE,int POST,double at,double af){
  Auto A; int P=2+PRE+POST,E=1+PRE; A.S=4*P; vector<pair<int,int>> m; m.push_back({0,0}); if(PRE)m.push_back({0,PRE}); else m.push_back({0,E});
  for(int k=2;k<=PRE;k++)m.push_back({k,k-1}); if(PRE)m.push_back({1,E}); m.push_back({E,E}); m.push_back({E,POST?E+1:0}); if(!POST)for(int k=1;k<=PRE;k++)m.push_back({E,k});
  for(int j=1;j<=POST;j++){int s=E+j; m.push_back({s,E}); if(j<POST)m.push_back({s,s+1}); else {m.push_back({s,0}); for(int k=1;k<=PRE;k++)m.push_back({s,k});}}
  for(int q=0;q<16;q++)for(int u=-1;u<2;u++){int pr=q>>3&1,po=q>>2&1,tr=q>>1&1,to=q&1; for(auto&x:m){int a=x.first,b=x.second; bool f=b==E,z=b>0; if((u==1&&!f)||(u==0&&f))continue;
    for(int g=0;g<4;g++){int gr=g>>1,go=g&1; if((gr&&!pr)||(go&&!po))continue; double v=0; if(!z)v+=at*(to-tr); if(pr&&!tr&&!gr)v-=af; if(po&&!to&&!go)v+=af; int nr=tr&&(z||(gr&&pr)),no=to&&(z||(go&&po)); A.E[sym(pr,po,tr,to,u)].push_back({4*a+g,4*b+2*nr+no,v,0,0});}}}
  A.st.assign(A.S,-INF); A.en.assign(A.S,-INF); for(int k=0;k<=PRE;k++)A.st[4*k]=0; A.en[0]=0; for(int j=0;j<=POST;j++)A.en[4*(E+j)]=0; A.el.assign(A.S,0);A.ek=A.el; return A;}
// coverage: idle 0, gap counters 1..GAP-1, event (len 1..LEAST)x4 ; value filled by setl
static Auto coverA(int LEAST,int GAP){
  Auto A; int B=GAP; A.S=B+4*LEAST; auto ev=[&](int l,int fl){return B+4*(l-1)+fl;}; const int dl[4]={0,-1,1,0};
  for(int q=0;q<16;q++)for(int u=-1;u<2;u++){int tr=q>>1&1,to=q&1,now=2*tr+to; auto&E=A.E[sym(q>>3&1,q>>2&1,tr,to,u)];
    for(int a=0;a<B;a++){ if(u!=1)E.push_back({a,u==0||a==0||a==GAP-1?0:a+1,0,0,0}); if(u==1)E.push_back({a,ev(LEAST,now),0,0,0}); else if(u<0&&a==0)E.push_back({a,ev(1,now),0,0,0}); }
    for(int l=1;l<=LEAST;l++)for(int f=0;f<4;f++){int a=ev(l,f); if(u!=0)E.push_back({a,ev(u==1?LEAST:min(l+1,LEAST),f|now),0,0,0}); if(u!=1&&l==LEAST)E.push_back({a,(u==0||GAP==1)?0:1,0,dl[f],f>0});}}
  A.st.assign(A.S,-INF);A.st[0]=0;A.en.assign(A.S,0);A.el.assign(A.S,0);A.ek=A.el; for(int l=1;l<LEAST;l++)for(int f=0;f<4;f++)A.en[ev(l,f)]=-INF; return A;}
static void setl(Auto&A,int sg,double c){for(auto&L:A.E)for(auto&e:L)e.v=sg*e.l+c*e.k;}
struct Rec{int n,nc,C; vector<i8> r,o,y,u,dis,y1; vector<float> pp; vector<int> cl; vector<int> len,g0,g1; vector<char> rated; // cells 0..n-1, clip c = cells [1+c*C, ...)
  double h[4],T[2],F[2]; int DK[4]; vector<double> pw; vector<pair<int,int>> W; vector<int> s_;
  int b(int c)const{return min(1+c*C,n-1);} int S(int i,int u_)const{return sym(r[i-1],o[i-1],r[i],o[i],u_);} };
static double fw(const Auto&A,const Rec&R,vector<double>*st=0,int*Lo=0,int*Ko=0){ // forward; st: value at every clip start (state of the cell before)
  int S=A.S; double V[256],X[256]; int l[256],k[256],l2[256],k2[256]; bool t=Lo; for(int s=0;s<S;s++){V[s]=A.st[s];l[s]=k[s]=0;} if(st)st->assign((size_t)(R.nc+1)*S,-INF);
  for(int i=1;i<R.n;i++){ if(st&&(i-1)%R.C==0&&(i-1)/R.C<R.nc)memcpy(&(*st)[(size_t)((i-1)/R.C)*S],V,S*8); const auto&E=A.E[R.S(i,R.u[i])]; for(int s=0;s<S;s++)X[s]=-INF;
    if(t){for(auto&e:E){double v=V[e.a]+e.v; if(v>X[e.b]){X[e.b]=v;l2[e.b]=l[e.a]+e.l;k2[e.b]=k[e.a]+e.k;}} memcpy(l,l2,S*4);memcpy(k,k2,S*4);} else for(auto&e:E){double v=V[e.a]+e.v; if(v>X[e.b])X[e.b]=v;}
    memcpy(V,X,S*8);} 
  double m=-INF; for(int s=0;s<S;s++)if(V[s]+A.en[s]>m){m=V[s]+A.en[s]; if(t){*Lo=l[s];*Ko=k[s];}} return m;}
static void bw(const Auto&A,const Rec&R,vector<double>&st){ // value from the state of the last cell of clip c-1 .. index c (boundary before clip c)
  int S=A.S; double V[256],X[256]; for(int s=0;s<S;s++)V[s]=A.en[s]; st.assign((size_t)(R.nc+1)*S,-INF);
  for(int i=R.n-1;i>=1;i--){ // V = value after cell i
    if(i==R.n-1){} const auto&E=A.E[R.S(i,R.u[i])]; if((i)%R.C==0||i==R.n-2||i==R.n-1){int c=(i-1)/R.C+1; if(c<=R.nc&&(i==R.b(c)-1))memcpy(&st[(size_t)c*S],V,S*8);} 
    for(int s=0;s<S;s++)X[s]=-INF; for(auto&e:E){double v=V[e.b]+e.v; if(v>X[e.a])X[e.a]=v;} memcpy(V,X,S*8);} }
static double mid(const Auto&A,const Rec&R,const vector<double>&f,const vector<double>&b,int c0,int c1,int sc){ // clips c0..c1-1 get scenario sc (0 none,1 y1,2 truth)
  int S=A.S; double V[256],X[256]; memcpy(V,&f[(size_t)c0*S],S*8); int e=R.b(c1);
  for(int i=R.b(c0);i<e;i++){int q=R.u[i]>=0?R.u[i]:sc==0?0:sc==1?R.y1[i]:R.y[i]; for(int s=0;s<S;s++)X[s]=-INF; for(auto&d:A.E[R.S(i,q)]){double v=V[d.a]+d.v; if(v>X[d.b])X[d.b]=v;} memcpy(V,X,S*8);}
  double m=-INF; const double*B=&b[(size_t)c1*S]; for(int s=0;s<S;s++)m=max(m,V[s]+B[s]); return m;}
static const i8*KNOWN=0; static const double*DRAWS=0; static int ND=0; static double LEVEL=0; static double EXTRA[3]={0,0,0}; static const double*EACH=0; static const double*OWNW=0;
struct Case{ vector<Rec> R; vector<double> wt,wf; double m,g,rho; Auto AT[2],AF[2],AC[2]; int PRE,POST;
  // h index: 0 max guard, 1 min guard(m*g), 2 max m, 3 min m
  double mm(int q)const{return q<2?m*g:m;}
  void lim(Rec&x){ for(int s=0;s<2;s++){x.T[s]=(s?-1:1)*round(fw(AT[s],x)); x.F[s]=(s?-1:1)*round(fw(AF[s],x));}
    for(int q=0;q<4;q++){int sg=q&1?-1:1; double ka=mm(q)*(1-rho)/rho,lam=x.h[q]; for(int it=0;it<60;it++){setl(AC[q&1],sg,-sg*lam*rho); int L,K; fw(AC[q&1],x,0,&L,&K); double h=(L+ka)/(1-rho+rho*K); x.DK[q]=K; if(it&&fabs(h-lam)<1e-12){lam=h;break;} lam=h;} x.h[q]=lam;} }
  // value of side: crit 0 T,1 F,2 L ; s 0 max 1 min
  double val(int j,int s,bool guard)const{double v=0,mx=-INF; for(size_t i=0;i<R.size();i++){double a=j==0?wt[i]*R[i].T[s]:j==1?wf[i]*R[i].F[s]:R[i].h[(guard?0:2)+s]-(guard?m*g:m)/rho; v+=a; mx=max(mx,a);} if(j==2&&mx<=1e-9)v=-INF; return v;}
  double need(int j,int s,bool guard)const{double t=j==2?0:(guard?g:1.); double v=val(j,s,guard); double e=j==2?1e-9:1e-12; return s==0?(v<t-e?0:v-t+1e-9):(v>=t-e?0:t-v);}  // 0 = certified
  vector<double> own; vector<double> om[2][3]; double nd2[2][3]; long over2[2][3];
  double z(int i,int j,int s)const{return j==0?wt[i]*R[i].T[s]-own[i]:j==1?wf[i]*R[i].F[s]-own[i]:R[i].h[2+s]-m/rho;}
  void second(){ int n=R.size(),k=(int)floor(LEVEL*ND+1e-9); vector<pair<double,int>> v(ND); for(int j=0;j<3;j++)for(int s=0;s<2;s++){ vector<double> a(n); for(int i=0;i<n;i++)a[i]=z(i,j,s); long c=0;
      for(int b=0;b<ND;b++){const double*q=DRAWS+(size_t)b*n; double t=EXTRA[j]+(EACH?EACH[b*3+j]:0.),mx=EXTRA[j]>0||EACH?1.:-1.; for(int i=0;i<n;i++)if(q[i]>0){t+=q[i]*a[i];mx=max(mx,a[i]);} if(mx<=1e-9)t=-1e6; c+=t>=-1e-9; v[b]={-t,b};}
      over2[s][j]=c; sort(v.begin(),v.end()); double t=-v[k].first; nd2[s][j]=s==0?(c<=k?0:t+2e-9):(c>k?0:-t); int w=max(ND/50,1),l=max(0,k-w),u=min(ND-1,k+w); om[s][j].assign(n,0.); for(int x=l;x<=u;x++){const double*q=DRAWS+(size_t)v[x].second*n; for(int i=0;i<n;i++)om[s][j][i]+=q[i]/(u-l+1);} } }
  int answer2()const{ bool sf=1,no=0,un=1; for(int j=0;j<3;j++){sf&=nd2[0][j]==0; no|=nd2[1][j]==0; un&=need(j,0,0)==0;} return sf?1:(no&&un)?4:0; }
  int answer()const{bool sf=1,st=0,un=1,ov=0; for(int j=0;j<3;j++){sf&=need(j,0,1)==0; st|=need(j,1,0)==0; un&=need(j,0,0)==0; ov|=need(j,1,1)==0;} return sf?1:st?3:(un&&ov)?2:0;} };
static void measure(const Case&C,const vector<vector<i8>>&Y,double*out,vector<double>*zz=0){ // direct M components
  double t=0,f=0,a=0,q=0; for(size_t i=0;i<C.R.size();i++){const Rec&x=C.R[i]; const auto&y=Y[i]; int n=x.n; vector<char> z(n,0); double L=0,K=0; for(int s=1;s<n;){ if(!y[s]){s++;continue;} int e=s; bool r=0,o=0; while(e<n&&y[e]){r|=x.r[e];o|=x.o[e];e++;} for(int k=max(0,s-C.PRE);k<min(n,e+C.POST);k++)z[k]=1; L+=r&&!o; L-=o&&!r; K+=r||o; s=e;}
    int T=0,F=0; bool hr=0,ho=0; for(int k=1;k<n;k++){ if(!z[k])T+=x.o[k]-x.r[k]; if(x.r[k-1]&&!x.r[k]){F-=!hr;hr=0;} if(x.o[k-1]&&!x.o[k]){F+=!ho;ho=0;} if(x.r[k])hr|=z[k]; if(x.o[k])ho|=z[k]; } t+=C.wt[i]*T; f+=C.wf[i]*F; if(zz){zz[0].push_back(C.wt[i]*T-C.own[i]);zz[1].push_back(C.wf[i]*F-C.own[i]);zz[2].push_back(K>0?(L-C.m*K)/(1+(K-1)*C.rho):0);} if(K>0){double v=1/(1+(K-1)*C.rho); a+=v*L;q+=v*K;} }
  out[0]=t;out[1]=f;out[2]=q>0?a/q/C.m:0; }
static void part2(vector<double>*zz,bool*bad){ int k=(int)floor(LEVEL*ND+1e-9),n=zz[0].size(); for(int j=0;j<3;j++){long c=0; for(int b=0;b<ND;b++){const double*q=DRAWS+(size_t)b*n; double t=EXTRA[j]+(EACH?EACH[b*3+j]:0.),mx=EXTRA[j]>0||EACH?1.:-1.; for(int i=0;i<n;i++)if(q[i]>0){t+=q[i]*zz[j][i];mx=max(mx,zz[j][i]);} c+=mx>1e-9&&t>=-1e-9;} bad[j]=c>k;} }
struct Cand{int i,c0,c1;double cost;int kd;double g0[3],g1[3],p;double sc;};
#define API __declspec(dllexport)
extern "C" {
static const i8*PRIOR=0; static int*ORD=0; static double*LOG=0; API void trace(int*a,double*b){ORD=a;LOG=b;}
API void prior(const i8*k){PRIOR=k;}
API void known(const i8*k){KNOWN=k;}
API void each(const double*e){EACH=e;}
API void extra(const double*e){for(int j=0;j<3;j++)EXTRA[j]=e[j];}
API void cohort(int n,const double*c,double lev,const double*w){ND=n;DRAWS=c;LEVEL=lev;OWNW=w;}
// opt: 0 mode(0 prior,1 oracle labels) 1 batch 2 use pool 3 prune 4 LEAST 5 GAP 6 mixture 7 target from oracle 8 max window 9 seed 10 minbatch frac  11 disputes later
// out: 0 verdict,1 clips two readers,2 clips third,3 pruned clips,4 Mfull T,F,L (4,5,6) 7 full verdict 8 batches 9 first target
API void run(int nr,const int*len,const i8*r,const i8*o,const i8*y,const i8*dis,const float*pool,const double*wt,const double*wf,double m,double g,double rho,int PRE,int POST,int CL,const double*opt,double*out,i8*ratedout){
  Case C; C.m=m;C.g=g;C.rho=rho;C.PRE=PRE;C.POST=POST; for(int s=0;s<2;s++){C.AT[s]=falseA(PRE,POST,s?-1:1,0);C.AF[s]=falseA(PRE,POST,0,s?-1:1);C.AC[s]=coverA((int)opt[4],(int)opt[5]);}
  bool TM=opt[15]>0; const double OP=opt[16],OQ=opt[21]*opt[16],BM=opt[17],GR=opt[18],TH=opt[19],RD=opt[20]>0?opt[20]:2; double spent=0,seen=0,opens=0; bool whole=0; double Tall0=-1; bool oracle=opt[0]==1; int maxw=(int)opt[8]; mt19937 rng((int)opt[9]+1); uniform_real_distribution<double> U(0,1);
  long at=0; for(int i=0;i<nr;i++){Rec x; x.C=CL; int n=len[i],nc10=(n+9)/10; vector<char> near(nc10,0); for(int k=0;k<n;k++)if(r[at+k]|o[at+k]){int c=k/10; for(int d=-2;d<=2;d++)if(c+d>=0&&c+d<nc10)near[c+d]=1;}
    x.r={0};x.o={0};x.y={0};x.dis={0};x.pp={0};x.cl={-1}; int lastc=-1; for(int c=0;c<nc10;c++)if(near[c]){
      if(CL==10&&lastc>=0&&c>lastc+1){ bool all=1,kz=0,dd=0; for(int k=10*(lastc+1);k<10*c;k++){all&=y[at+k]==1; dd|=dis[at+k]!=0; kz|=KNOWN&&KNOWN[at+k];} for(int k=0;k<10;k++){x.r.push_back(0);x.o.push_back(0);x.y.push_back(all);x.dis.push_back(dd);x.pp.push_back(0);x.cl.push_back(kz?-2:-3);} x.len.push_back(c-lastc-1);x.g0.push_back(at+10*(lastc+1));x.g1.push_back(at+10*c);}
      lastc=c; x.len.push_back(1);x.g0.push_back(-1);x.g1.push_back(-1); for(int k=10*c;k<10*c+10;k++){bool in=k<n; x.r.push_back(in?r[at+k]:0);x.o.push_back(in?o[at+k]:0);x.y.push_back(in?y[at+k]:0);x.dis.push_back(in?dis[at+k]:0);x.pp.push_back(in?pool[at+k]:0);x.cl.push_back(in?at+k:-2);}}
    // cells past the end stay known 0
    for(auto v:{&x.r,&x.o,&x.y,&x.dis})v->push_back(0); x.pp.push_back(0);x.cl.push_back(-2); x.n=x.r.size(); x.nc=(x.n-2+CL-1)/CL; x.u.assign(x.n,-1); for(int k=0;k<x.n;k++)if(x.cl[k]!=-3&&(x.cl[k]<0||(KNOWN&&KNOWN[x.cl[k]])))x.u[k]=0; x.len.resize(max(x.nc,(int)x.len.size()),1);x.g0.resize(x.len.size(),-1);x.g1.resize(x.len.size(),-1); if(PRIOR)for(int k=1;k<x.n-1;k++)if(x.u[k]<0){bool d=1; if(x.cl[k]>=0)d=PRIOR[x.cl[k]]; else {int c=(k-1)/CL; for(int q=x.g0[c];q<x.g1[c];q++)d&=PRIOR[q]!=0;} if(d)x.u[k]=x.y[k];} x.y1.assign(x.n,0); for(int k=0;k<x.n;k++)x.y1[k]=x.r[k]|x.o[k]; x.rated.assign(x.nc,0); if(KNOWN)for(int c=0;c<x.nc;c++){bool al=1; for(int k=1+c*CL;k<min(1+(c+1)*CL,x.n-1);k++)al&=x.u[k]>=0; if(al)x.rated[c]=1;} for(double&h:x.h)h=1; 
    // windows
    x.pw.assign(x.n,0); vector<char> nz(x.nc,0); for(int k=1;k<x.n-1;k++)if(x.y1[k])for(int d=-1;d<=1;d++){int c=(k-1)/CL+d; if(c>=0&&c<x.nc)nz[c]=1;}
    for(int c=0;c<x.nc;c++)for(int w=1;w<=maxw&&c+w<=x.nc;w++){bool a=nz[c]&&nz[c+w-1]; if(a)x.W.push_back({c,c+w});}
    for(int c=0;c<x.nc;c++)if(x.g0[c]>=0&&!x.rated[c])x.W.push_back({c,c+1});
    for(int s=1;s<x.n;){if(!x.y1[s]){s++;continue;} int e=s; while(x.y1[e])e++; int c0=(s-1)/CL,c1=(e-2)/CL+1; for(int a=0;a<2;a++)for(int b=0;b<2;b++){int d0=max(0,c0-a),d1=min(x.nc,c1+b); if(d1-d0>maxw)x.W.push_back({d0,d1});} s=e;}
    sort(x.W.begin(),x.W.end()); x.W.erase(unique(x.W.begin(),x.W.end()),x.W.end());
    C.R.push_back(x); at+=n; }
  C.wt.assign(wt,wt+nr);C.wf.assign(wf,wf+nr);
  { vector<vector<i8>> Y; for(auto&x:C.R)Y.push_back(x.y); double M[3]; measure(C,Y,M); for(int j=0;j<3;j++)out[4+j]=M[j]; double q=max(M[0],max(M[1],M[2])); out[7]=q<g-1e-9?1:q>=1-1e-9?3:2; if(ND){vector<double> zz[3]; double M2[3]; C.own.assign(nr,0.); double tot=0; for(int i=0;i<nr;i++)tot+=OWNW[i]; for(int i=0;i<nr;i++)C.own[i]=OWNW[i]/tot; measure(C,Y,M2,zz); bool bad[3]; part2(zz,bad); if(q<g-1e-9&&(bad[0]||bad[1]||bad[2]))out[7]=2; } }
  // clusters for the prior: class 0 common,1 old only,2 new only ; bins by pool
  struct Cl{int i,s,e,cls;double pf;int st;}; vector<Cl> K; for(int i=0;i<nr;i++){auto&x=C.R[i]; for(int s=1;s<x.n;){if(!x.y1[s]){s++;continue;} int e=s; bool a=0,b=0;double pf=0; while(x.y1[e]){a|=x.r[e];b|=x.o[e];pf=max(pf,(double)x.pp[e]);e++;} K.push_back({i,s,e,a&&b?0:a?1:2,pf,-1}); s=e;}}
  double hit[3][5],num[3][5]; const double pm[3]={.7,.35,.35}; auto bin=[&](double f){return opt[2]>0?min(4,(int)(f*5)):0;}; for(int c=0;c<3;c++)for(int b=0;b<5;b++){num[c][b]=4; hit[c][b]=4*(opt[2]>0?.1+.75*(b+.5)/5:pm[c]);}
  auto prob=[&](Cl&k){return k.st>=0?(double)k.st:hit[k.cls][bin(k.pf)]/num[k.cls][bin(k.pf)];};
  vector<char> dirty(nr,1); vector<vector<Cand>> cache(nr); vector<char> cs(nr*2,0); vector<vector<Cand>> cc[2]; cc[0].resize(nr);cc[1].resize(nr); vector<int> logi,logc; int two=0,third=0,bat=0; bool phase3=0,was_ns=0,ph2=0; int ans; int jstar=-1;
  double P[4]={0,0,0,0};
  while(true){ for(int i=0;i<nr;i++)if(dirty[i]){C.lim(C.R[i]);dirty[i]=0;cs[2*i]=cs[2*i+1]=0;} ans=C.answer(); if(opt[23]>0){ for(int s=0;s<2;s++){ out[24+2*s]=C.val(0,s,0); out[25+2*s]=C.val(1,s,0); double lo=-25,hi=25; for(int it=0;it<22;it++){ double q=(lo+hi)/2; C.m=q*m; for(auto&x:C.R){int sg=s?-1:1; double ka=C.m*(1-rho)/rho,lam=x.h[2+s]; for(int k=0;k<60;k++){setl(C.AC[s],sg,-sg*lam*rho); int L,K; fw(C.AC[s],x,0,&L,&K); double h=(L+ka)/(1-rho+rho*K); if(k&&fabs(h-lam)<1e-12){lam=h;break;} lam=h;} x.h[2+s]=lam;} double v=0; for(auto&x:C.R)v+=x.h[2+s]-C.m/rho; (v>0?lo:hi)=q; } out[28+s]=(lo+hi)/2; } return; } if(LOG){LOG[2*bat]=seen;LOG[2*bat+1]=opens;} if(ND){C.second(); int a2=C.answer2(); if(ans>=2||(ans==1&&a2==1))break; if(a2==4){ans=2;break;} if(ans==1&&!ph2){ph2=1; fill(cs.begin(),cs.end(),0);} ans=0; } else if(ans)break; bat++; if(ph2&&out[11]==0)out[11]=two;
    // which verdict is likely: samples of labels
    fill(P,P+4,0.); double EM[3]={0,0,0},PF[3]={0,0,0},PO[3]={0,0,0}; int NS=oracle?1:40; auto beta=[&](double a,double b){gamma_distribution<double> ga(max(a,.05),1),gb(max(b,.05),1); double x=ga(rng),y=gb(rng); return x/max(x+y,1e-12);}; for(int s=0;s<NS;s++){double dr[3][5]; if(opt[14])for(int c=0;c<3;c++)for(int b=0;b<5;b++)dr[c][b]=beta(hit[c][b],num[c][b]-hit[c][b]); vector<vector<i8>> Y; for(auto&x:C.R){Y.push_back(x.u); if(oracle)Y.back()=x.y; else for(auto&v:Y.back())if(v<0)v=0;} if(!oracle)for(auto&k:K){auto&x=C.R[k.i]; bool z=U(rng)<(opt[14]&&k.st<0?dr[k.cls][bin(k.pf)]:prob(k)); if(z)for(int q=k.s;q<k.e;q++)if(x.u[q]<0)Y[k.i][q]=1;} double M[3]; vector<double> zz[3]; measure(C,Y,M,ph2?zz:0); if(ph2){bool bad[3]; part2(zz,bad); bool any=0; for(int j=0;j<3;j++){any|=bad[j];PF[j]+=bad[j]*1./NS;PO[j]=PF[j];} P[any?3:1]+=1./NS; continue;} for(int j=0;j<3;j++){EM[j]+=M[j]/NS;PF[j]+=(M[j]>=g)*1./NS;PO[j]+=(M[j]>=1)*1./NS;} double q=max(M[0],max(M[1],M[2])); P[q<g-1e-9?1:q>=1-1e-9?3:2]+=1./NS;}
    double pS=P[1]+.5*P[2],pX=P[3]+.5*P[2]; if(opt[7]==1)pS=pX=.5; else if(opt[6]==0){int b=P[1]>=P[3]&&P[1]>=P[2]?1:P[3]>=P[2]?3:2; pS=b==1?1:b==2?.5:0; pX=1-pS;} if(TM&&ph2&&opt[22]>0){pS=max(pS,opt[22]);pX=max(pX,opt[22]);} bool ns=!ph2&&P[2]>=P[1]&&P[2]>=P[3]; if(ns!=was_ns){fill(cs.begin(),cs.end(),0);was_ns=ns;} if(bat==1)out[9]=ns?2:P[1]>=P[3]?1:3;
    vector<Cand> all; for(int sd=0;sd<2;sd++){ if((sd?pX:pS)<.02)continue; for(int i=0;i<nr;i++)if(!cs[2*i+sd]){ auto&x=C.R[i]; cs[2*i+sd]=1; auto&V=cc[sd][i]; V.clear(); for(auto&w:x.W){double co=0; bool h0=0,h3=0; int ln=0; for(int c=w.first;c<w.second;c++){co+=(x.rated[c]==0?2:x.rated[c]==3?1:0)*x.len[c];h0|=x.rated[c]==0;h3|=x.rated[c]==3;ln+=x.len[c];} int kd=h0?0:1; if(TM&&h0&&h3)continue; if(TM&&co)co=(kd?1:RD)*(ln+OQ); if(co)V.push_back({i,w.first,w.second,co,kd,{0,0,0},{0,0,0},0,0});}
        for(int j=0;j<3;j++){ Auto*A; double sw; if(j==0){A=&C.AT[sd];sw=C.wt[i];}else if(j==1){A=&C.AF[sd];sw=C.wf[i];}else{int q=sd==0?(ns||ph2?2:0):(ns?1:3); int sg=sd?-1:1; setl(C.AC[sd],sg,-sg*x.h[q]*rho); A=&C.AC[sd]; sw=1/(1-rho+rho*x.DK[q]);}
          vector<double> f,b; double top=fw(*A,x,&f); bw(*A,x,b); for(auto&c:V){ if(oracle)c.g0[j]=c.g1[j]=sw*(top-mid(*A,x,f,b,c.c0,c.c1,2)); else {c.g0[j]=sw*(top-mid(*A,x,f,b,c.c0,c.c1,0)); c.g1[j]=sw*(top-mid(*A,x,f,b,c.c0,c.c1,1));}} } } }
    // probability of an event in a window
    if(!oracle)for(auto&k:K){double p=prob(k); auto&x=C.R[k.i]; for(int q=k.s;q<k.e;q++)x.pw[q]=p;}
    auto score=[&](int sd,vector<Cand>&Q){ // expected progress per clip
      Q.clear(); for(int i=0;i<nr;i++)for(auto c:cc[sd][i]){auto&x=C.R[i]; double no=1; if(!oracle){double last=-1; for(int q=x.b(c.c0);q<x.b(c.c1);q++)if(x.y1[q]&&x.u[q]<0){if(x.pw[q]!=last||!x.y1[q-1])no*=1-x.pw[q]; last=x.pw[q];}} c.p=1-no; Q.push_back(c);}
      bool gd=(sd==0)!=ns; double nd[3]; for(int j=0;j<3;j++)nd[j]=ph2?C.nd2[sd][j]:C.need(j,sd,gd); 
      auto eg=[&](const Cand&c,int j){return ((1-c.p)*c.g0[j]+c.p*c.g1[j])*(ph2?C.om[sd][j][c.i]:1.);};
      if(opt[7]==1){for(auto&c:Q){c.sc=0;for(int j=0;j<3;j++)if(C.need(j,0,1)>0){double wd=0;for(int i=0;i<nr;i++)wd+=j==0?C.wt[i]*(C.R[i].T[0]-C.R[i].T[1]):j==1?C.wf[i]*(C.R[i].F[0]-C.R[i].F[1]):C.R[i].h[0]-C.R[i].h[3]; c.sc+=eg(c,j)/max(wd,1e-9)/c.cost;}}}
      else if(sd==0){for(auto&c:Q){c.sc=0;for(int j=0;j<3;j++)if(nd[j]>0)c.sc+=(opt[14]&&!oracle?opt[14]+PF[j]:1.)*min(eg(c,j)/nd[j],1.)/c.cost;}}
      else{ double bestn=INF;int bj=-1; for(int j=0;j<3;j++){ if(nd[j]>INF/2)nd[j]=1; if(ph2?C.nd2[0][j]==0:C.need(j,0,ns)==0)continue; vector<pair<double,int>> v; for(auto&c:Q){double e=eg(c,j); if(e>1e-12)v.push_back({e/c.cost,&c-&Q[0]});} sort(v.rbegin(),v.rend()); double s=0,n=0; set<pair<int,int>> us; for(auto&z:v){auto&c=Q[z.second]; bool ov=0; for(int k=c.c0;k<c.c1;k++)ov|=us.count({c.i,k}); if(ov)continue; for(int k=c.c0;k<c.c1;k++)us.insert({c.i,k}); s+=eg(c,j);n+=c.cost; if(s>=nd[j])break;} double est=s>=nd[j]?n:n+1e4*(nd[j]-s)/max(nd[j],1e-9); if(ph2)est/=PF[j]+.02; else if(!oracle&&opt[14])est/=((ns?PF[j]:PO[j])+.02); else if(!oracle){double th=ns?C.g:1.; if(EM[j]<.9*th)est*=1+5*(th-max(EM[j],0.));} if(est<bestn){bestn=est;bj=j;}} jstar=bj; for(auto&c:Q)c.sc=bj<0?0:min(eg(c,bj)/nd[bj],1.)/c.cost; } };
    vector<Cand> Q0,Q1; if(pS>=.02)score(0,Q0); if(pX>=.02)score(1,Q1); for(auto&c:Q0)c.sc*=pS; for(auto&c:Q1)c.sc*=pX; 
    if(Q0.size()&&Q1.size()){ // same windows in the same order
      for(size_t k=0;k<Q0.size();k++)Q0[k].sc+=Q1[k].sc; } vector<Cand>&Q=Q0.size()?Q0:Q1;
    if(!TM)sort(Q.begin(),Q.end(),[](const Cand&a,const Cand&b){return a.sc>b.sc;});
    double sg_[3]={0,0,0},nq[3]; for(int j=0;j<3;j++)nq[j]=ph2?C.nd2[pS>=pX?0:1][j]:ns?C.need(j,0,0):pS>=pX?C.need(j,0,1):C.need(j,1,0); int B=max((int)opt[1],(int)(opt[10]*two)),got=0; double prog=0; vector<pair<int,int>> pick; vector<char> was;
    if(TM){
      auto done=[&](const Rec&x,int kd){ double t=0; int last=-1; double gap=0; for(int c=0;c<x.nc;c++){ bool w=x.rated[c]==(kd?3:0); if(w){ t+=last<0?OP:min(OP,gap); t+=x.len[c]; last=c; gap=0; } else gap+=x.len[c]; } return t*(kd?1:RD); };
      vector<double> rest(nr); double Tall=0; for(int i=0;i<nr;i++){rest[i]=done(C.R[i],0)+done(C.R[i],1);Tall+=rest[i];} if(Tall0<0)Tall0=Tall;
      vector<vector<const Cand*>> L(2*nr); double lmax=0; for(auto&c:Q)if(c.sc>1e-12){L[2*c.i+c.kd].push_back(&c);lmax=max(lmax,c.sc);}
      double Bt=max(BM,GR*spent); vector<const Cand*> best; double bt=0,Ten=-1; bool have=0;
      auto solve=[&](double lam,vector<const Cand*>&out)->double{ out.clear(); double T=0; for(int i=0;i<nr;i++)for(int kd=0;kd<2;kd++){ auto&W=L[2*i+kd]; if(W.empty())continue; const Rec&x=C.R[i]; double mu=lam*(kd?1:RD); int n=x.nc; static vector<double> op,cl; static vector<int> fo,fc; op.assign(n+1,-INF);cl.assign(n+1,-INF);fo.assign(n+1,-9);fc.assign(n+1,-9); cl[0]=0; size_t z=0;
          for(int c=0;c<=n;c++){ if(op[c]>cl[c]){cl[c]=op[c];fc[c]=1;} if(c==n)break; if(cl[c]>cl[c+1]){cl[c+1]=cl[c];fc[c+1]=0;} bool st=0; while(z<W.size()&&W[z]->c0<c)z++; for(size_t q=z;q<W.size()&&W[q]->c0==c;q++){ const Cand&w=*W[q]; double ln=0; for(int k=w.c0;k<w.c1;k++)ln+=x.len[k]; double base=op[c],b2=cl[c]-mu*OQ; bool nw=b2>base; double v=max(base,b2)+w.sc*w.cost-mu*ln; if(v>op[w.c1]){op[w.c1]=v;fo[w.c1]=(int)(&w-W[0]>=0?0:0)+2*(int)q+(nw?1:0);} } double v=op[c]-mu*x.len[c]; if(v>op[c+1]){op[c+1]=v;fo[c+1]=-1;} }
          int c=n; bool inop=0; while(c>0||inop){ if(!inop){ if(fc[c]==1)inop=1; else if(fc[c]==0)c--; else break; } else { int f=fo[c]; if(f==-1)c--; else if(f<0)break; else { const Cand*w=W[f>>1]; out.push_back(w); c=w->c0; if(f&1)inop=0; } } } }
        // time with joined gaps
        vector<vector<pair<int,int>>> P(2*nr); for(auto w:out)P[2*w->i+w->kd].push_back({w->c0,w->c1}); for(int i=0;i<2*nr;i++)if(P[i].size()){ sort(P[i].begin(),P[i].end()); const Rec&x=C.R[i/2]; double t=0; int e=-1; for(auto&p:P[i]){ double g_=OP; if(e>=0){g_=0; for(int k=e;k<p.first&&g_<OP;k++)g_+=x.len[k]; g_=min(g_,OP);} t+=g_; for(int k=p.first;k<p.second;k++)t+=x.len[k]; e=p.second; } T+=t*(i&1?1:RD); } return T; };
      auto enough=[&](const vector<const Cand*>&v){ double g_[3]={0,0,0}; for(auto p:v)for(int j=0;j<3;j++)g_[j]+=((1-p->p)*p->g0[j]+p->p*p->g1[j])*(ph2?C.om[pS>=pX?0:1][j][p->i]:1.); bool en=1,any=0; for(int j=0;j<3;j++)if(nq[j]>0&&(pS>=pX||j==jstar)){any=1;en&=g_[j]>=1.1*nq[j];} return any&&en; };
      if(!whole&&lmax>0){ vector<const Cand*> cur; double lam=lmax; for(int it=0;it<40;it++){ double lprev=lam; lam*=it<4?.8:.6; double t=solve(lam,cur); if(cur.empty())continue; bool en=enough(cur); if(!have||bt<Bt*.7){ if(t>Bt*1.3){ double lo=lam,hi=lprev; for(int b=0;b<7&&(t>Bt*1.3||t<Bt*.7);b++){ double md=sqrt(lo*hi); vector<const Cand*> c2; double t2=solve(md,c2); if(c2.empty()||t2<Bt*.7){hi=md; if(!c2.empty()&&(!have||t2>bt)){best=c2;bt=t2;have=1;}} else { lo=md; if(t2<t){t=t2;cur=c2;} } } } if(!have||bt<Bt*.7){best=cur;bt=t;have=1;} en=enough(cur); } if(en){Ten=t;break;} if(t>Tall)break; if(bat==1&&t>=Bt)break; } 
        if(bt>Bt*1.5&&best.size()>1){ vector<pair<double,int>> o; vector<double> sg(nr,0.),tg(nr,0.); for(auto w:best){sg[w->i]+=w->sc*w->cost;tg[w->i]+=w->cost;} vector<int> rk(nr); for(int i=0;i<nr;i++)rk[i]=i; sort(rk.begin(),rk.end(),[&](int a,int b){double x=tg[a]>0?sg[a]/tg[a]:-1,y=tg[b]>0?sg[b]/tg[b]:-1; return x>y||(x==y&&a<b);}); vector<int> ps(nr); for(int i=0;i<nr;i++)ps[rk[i]]=i; sort(best.begin(),best.end(),[&](const Cand*a,const Cand*b){return ps[a->i]!=ps[b->i]?ps[a->i]<ps[b->i]:a->kd!=b->kd?a->kd<b->kd:a->c0<b->c0;}); double t=0; size_t k=0; int li=-1,e=0; for(;k<best.size();k++){auto w=best[k]; const Rec&x=C.R[w->i]; double g_=OP; if(li==2*w->i+w->kd){g_=0; for(int c=e;c<w->c0&&g_<OP;c++)g_+=x.len[c];} t+=min(g_,OP)*(w->kd?1:RD); for(int c=w->c0;c<w->c1;c++)t+=x.len[c]*(w->kd?1:RD); li=2*w->i+w->kd;e=w->c1; if(t>=Bt)break;} if(k+1<best.size())best.resize(k+1); }
        if(TH>0&&spent+Tall>=TH)whole=1; }
      if(whole){ vector<pair<double,int>> v; vector<double> g_(nr,0.); for(auto&c:Q)g_[c.i]+=c.sc; for(int i=0;i<nr;i++)if(rest[i]>0)v.push_back({g_[i]/rest[i],i}); sort(v.rbegin(),v.rend()); double t=0; for(auto&p:v){ if(t>0&&t+rest[p.second]>max(Bt,.05*Tall0))break; auto&x=C.R[p.second]; t+=rest[p.second]; for(int k=0;k<x.nc;k++)if(x.rated[k]==0||x.rated[k]==3){was.push_back(x.rated[k]);x.rated[k]=2;pick.push_back({p.second,k});got+=x.len[k];} } }
      else for(auto w:best){ auto&x=C.R[w->i]; for(int k=w->c0;k<w->c1;k++)if(x.rated[k]==(w->kd?3:0)){was.push_back(x.rated[k]);x.rated[k]=2;pick.push_back({w->i,k});got+=x.len[k];} }
    }
    else for(auto&c:Q){ if(c.sc<=1e-12||got>=B)break; auto&x=C.R[c.i]; bool ok=1; for(int k=c.c0;k<c.c1;k++)ok&=x.rated[k]!=2; if(!ok)continue; if(opt[12]&&!phase3){for(int k=c.c0;k<c.c1;k++)ok&=x.rated[k]!=3; if(!ok)continue;} if(opt[13]&&got>=5){bool en=1,any=0; for(int j=0;j<3;j++)if(nq[j]>0&&(pS>=pX||j==jstar)){any=1; en&=sg_[j]>=1.1*nq[j];} if(any&&en)break;} for(int k=c.c0;k<c.c1;k++)if(x.rated[k]!=1){was.push_back(x.rated[k]);x.rated[k]=2;pick.push_back({c.i,k});got+=x.len[k];} prog+=c.sc*c.cost; for(int j=0;j<3;j++)sg_[j]+=((1-c.p)*c.g0[j]+c.p*c.g1[j])*(ph2?C.om[pS>=pX?0:1][j][c.i]:1.); if(oracle&&0)break; }
    if(!got&&opt[12]&&!phase3){phase3=1;continue;} if(!got){ for(int i=0;i<nr&&got<B;i++){auto&x=C.R[i]; for(int k=1;k<x.n-1&&got<B;k++)if(x.r[k]!=x.o[k])for(int d=-1;d<=1;d++){int c=(k-1)/CL+d; if(c>=0&&c<x.nc&&x.rated[c]!=1&&x.rated[c]!=2){was.push_back(x.rated[c]);x.rated[c]=2;pick.push_back({i,c});got+=x.len[c];}}} out[10]++; }
    if(!got){ // no single window helps: take unrated clips with output
      for(int i=0;i<nr&&got<B;i++){auto&x=C.R[i]; for(int k=1;k<x.n-1&&got<B;k++)if(x.y1[k]&&x.u[k]<0){int c=(k-1)/CL; if(x.rated[c]!=1&&x.rated[c]!=2){was.push_back(x.rated[c]);x.rated[c]=2;pick.push_back({i,c});got+=x.len[c];}}}
      if(!got)for(int i=0;i<nr&&got<B;i++){auto&x=C.R[i]; for(int c=0;c<x.nc&&got<B;c++)if(x.rated[c]!=1&&x.rated[c]!=2){was.push_back(x.rated[c]);x.rated[c]=2;pick.push_back({i,c});got+=x.len[c];}} out[8]+=0; if(!got)break; }
    if(TM){ set<pair<int,int>> a[2]; for(size_t z=0;z<pick.size();z++)a[was[z]==3].insert(pick[z]); for(int w=0;w<2;w++){ int li=-1,lc=-1; double mu=w?1:RD; vector<pair<int,int>> add; for(auto&p:a[w]){ auto&x=C.R[p.first]; if(p.first!=li){opens+=mu;spent+=mu*OP;} else { double g_=0; for(int k=lc+1;k<p.second&&g_<OP;k++)g_+=x.len[k]; if(g_<OP||lc+1==p.second){ seen+=mu*g_;spent+=mu*g_; for(int k=lc+1;k<p.second;k++)if(x.rated[k]==(w?3:0))add.push_back({p.first,k}); } else {opens+=mu;spent+=mu*OP;} } seen+=mu*x.len[p.second];spent+=mu*x.len[p.second]; li=p.first;lc=p.second; } for(auto&p:add){auto&x=C.R[p.first]; was.push_back(x.rated[p.second]);x.rated[p.second]=2;pick.push_back(p);got+=x.len[p.second];} } }
    {set<pair<int,int>> a[2]; for(size_t z=0;z<pick.size();z++)a[was[z]==3].insert(pick[z]); for(int w=0;w<2;w++)for(auto&p:a[w])out[18+w]+=!a[w].count({p.first,p.second-1});}
    for(size_t z=0;z<pick.size();z++){auto&p=pick[z]; auto&x=C.R[p.first]; bool d=0,re=was[z]==3; for(int k=x.b(p.second);k<x.b(p.second+1);k++){d|=x.dis[k]; if((x.cl[k]>=0||x.cl[k]==-3)&&(re||!opt[11]||!x.dis[k])){x.u[k]=x.y[k]; if(ORD&&x.cl[k]>=0)ORD[x.cl[k]]=bat; if(ORD&&x.cl[k]==-3)for(int w=x.g0[p.second];w<x.g1[p.second];w++)ORD[w]=bat;}} int ln=x.len[p.second]; if(re){x.rated[p.second]=1;third+=ln;} else {two+=ln; if(!opt[11]||!d){x.rated[p.second]=1;third+=d*ln;} else x.rated[p.second]=3; logi.push_back(p.first);logc.push_back(p.second);} dirty[p.first]=1;}
    for(auto&k:K)if(k.st<0&&dirty[k.i]){auto&x=C.R[k.i]; bool a=0,all1=1; for(int q=k.s;q<k.e;q++){a|=x.u[q]==1; all1&=x.u[q]>=0;} if(a||all1){k.st=a; hit[k.cls][bin(k.pf)]+=a; num[k.cls][bin(k.pf)]++;}}
  }
  out[20]=seen;out[21]=opens;out[22]=whole;out[23]=Tall0; out[0]=ans;out[1]=two;out[2]=third;out[8]=bat;out[3]=two;
  if(opt[3]){ // remove clips that are not needed, last first
    int kept=two; for(int z=(int)logi.size()-1;z>=0;z--){auto&x=C.R[logi[z]]; Rec sv=x; for(int k=x.b(logc[z]);k<x.b(logc[z]+1);k++)if(x.cl[k]>=0)x.u[k]=-1; C.lim(x); if(C.answer()!=ans)x=sv; else {kept--;x.rated[logc[z]]=0;}} out[3]=kept; }
  if(ratedout)for(auto&x:C.R)for(int k=0;k<x.n;k++)if(x.cl[k]>=0)ratedout[x.cl[k]]=x.u[k]>=0;
  if(ratedout)for(auto&x:C.R)for(int c=0;c<x.nc;c++)if(x.g0[c]>=0&&x.cl[x.b(c)]==-3&&x.u[x.b(c)]>=0)for(int k=x.g0[c];k<x.g1[c];k++)ratedout[k]=1;
  if(ND){for(int s=0;s<2;s++)for(int j=0;j<3;j++)out[12+3*s+j]=C.over2[s][j];}
}
// limits only, for the brute-force check: one recording ; v: Tmax,Tmin,Fmax,Fmin,hmax,hmin(m)
API void limits(int n,const i8*r,const i8*o,const i8*u,int PRE,int POST,int LEAST,int GAP,double m,double rho,double*v){
  Case C; C.m=m;C.g=.8;C.rho=rho; for(int s=0;s<2;s++){C.AT[s]=falseA(PRE,POST,s?-1:1,0);C.AF[s]=falseA(PRE,POST,0,s?-1:1);C.AC[s]=coverA(LEAST,GAP);} Rec x; x.C=10;x.r={0};x.o={0};x.u={0}; for(int i=0;i<n;i++){x.r.push_back(r[i]);x.o.push_back(o[i]);x.u.push_back(u[i]);} x.r.push_back(0);x.o.push_back(0);x.u.push_back(0);x.n=n+2;x.nc=(n+9)/10; for(double&h:x.h)h=1; C.lim(x);
  v[0]=x.T[0];v[1]=x.T[1];v[2]=x.F[0];v[3]=x.F[1];v[4]=x.h[2];v[5]=x.h[3]; 
  // consistency of the clip lookahead: scenario 0 on clip 0
  vector<double> f,b; double top=fw(C.AF[0],x,&f); bw(C.AF[0],x,b); v[6]=mid(C.AF[0],x,f,b,0,1,0); Rec y=x; for(int k=1;k<y.b(1);k++)if(y.u[k]<0)y.u[k]=0; v[7]=fw(C.AF[0],y); if(x.nc>1){v[8]=mid(C.AF[0],x,f,b,1,2,0); y=x; for(int k=y.b(1);k<y.b(2);k++)if(y.u[k]<0)y.u[k]=0; v[9]=fw(C.AF[0],y);} else v[8]=v[9]=0; }
}
