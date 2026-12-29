s = open("STUDY/patients/time/eng13.cpp", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep("static const i8*PRIOR=0;", "static const i8*PRIOR=0; static int*ORD=0; static double*LOG=0; API void trace(int*a,double*b){ORD=a;LOG=b;}")
rep("ans=C.answer(); if(ND){C.second();", """ans=C.answer(); if(opt[23]>0){ for(int s=0;s<2;s++){ out[24+2*s]=C.val(0,s,0); out[25+2*s]=C.val(1,s,0); double lo=-25,hi=25; for(int it=0;it<22;it++){ double q=(lo+hi)/2; C.m=q*m; for(auto&x:C.R){int sg=s?-1:1; double ka=C.m*(1-rho)/rho,lam=x.h[2+s]; for(int k=0;k<60;k++){setl(C.AC[s],sg,-sg*lam*rho); int L,K; fw(C.AC[s],x,0,&L,&K); double h=(L+ka)/(1-rho+rho*K); if(k&&fabs(h-lam)<1e-12){lam=h;break;} lam=h;} x.h[2+s]=lam;} double v=0; for(auto&x:C.R)v+=x.h[2+s]-C.m/rho; (v>0?lo:hi)=q; } out[28+s]=(lo+hi)/2; } return; } if(LOG){LOG[2*bat]=seen;LOG[2*bat+1]=opens;} if(ND){C.second();""")
rep("(re||!opt[11]||!x.dis[k]))x.u[k]=x.y[k];}", "(re||!opt[11]||!x.dis[k])){x.u[k]=x.y[k]; if(ORD&&x.cl[k]>=0)ORD[x.cl[k]]=bat; if(ORD&&x.cl[k]==-3)for(int w=x.g0[p.second];w<x.g1[p.second];w++)ORD[w]=bat;}}")
open("trace.cpp", "w", encoding="utf-8").write(s)
