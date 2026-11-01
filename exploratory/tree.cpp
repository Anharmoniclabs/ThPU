#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
using P=array<double,3>;
struct Node{P lo,hi,c; double moment; int begin,end,left=-1,right=-1;};
vector<P> sources; vector<Node> tree;
int build(int a,int b){
 Node q; q.begin=a;q.end=b;q.c={0,0,0};q.lo={1e100,1e100,1e100};q.hi={-1e100,-1e100,-1e100};q.moment=0;
 for(int i=a;i<b;i++)for(int k=0;k<3;k++){q.c[k]+=sources[i][k];q.lo[k]=min(q.lo[k],sources[i][k]);q.hi[k]=max(q.hi[k],sources[i][k]);}
 for(int k=0;k<3;k++)q.c[k]/=(b-a);
 for(int i=a;i<b;i++)for(int k=0;k<3;k++)q.moment+=pow(sources[i][k]-q.c[k],2);
 int id=tree.size();tree.push_back(q);
 if(b-a>16){int axis=0;for(int k=1;k<3;k++)if(q.hi[k]-q.lo[k]>q.hi[axis]-q.lo[axis])axis=k;int m=(a+b)/2;
 nth_element(sources.begin()+a,sources.begin()+m,sources.begin()+b,[axis](P x,P y){return x[axis]<y[axis];});
 int l=build(a,m),r=build(m,b);tree[id].left=l;tree[id].right=r;}
 return id;
}
constexpr double eps2=0.0001;
double direct(P x,int a,int b){double v=0;for(int i=a;i<b;i++){double d=eps2;for(int k=0;k<3;k++)d+=pow(x[k]-sources[i][k],2);v+=1/sqrt(d);}return v;}
struct Answer{double value=0,bound=0;long pairs=0,groups=0,nodes=0;};
void visit(int id,P x,double tol,Answer &out){
 auto &q=tree[id];out.nodes++;
 if(q.left<0){out.value+=direct(x,q.begin,q.end);out.pairs+=q.end-q.begin;return;}
 double near2=eps2,far2=eps2,center2=eps2;
 for(int k=0;k<3;k++){double d=max({q.lo[k]-x[k],0.0,x[k]-q.hi[k]});near2+=d*d;double f=max(abs(x[k]-q.lo[k]),abs(x[k]-q.hi[k]));far2+=f*f;center2+=pow(x[k]-q.c[k],2);}
 // Hessian norm <=2/(distance^2+eps^2)^(3/2).
 // First moment about centroid vanishes; Taylor remainder <= moment/near^3.
 double bound=q.moment/(near2*sqrt(near2));double lower=(q.end-q.begin)/sqrt(far2);
 if(bound<=tol*lower){out.value+=(q.end-q.begin)/sqrt(center2);out.bound+=bound;out.groups++;return;}
 visit(q.left,x,tol,out);visit(q.right,x,tol,out);
}
double now(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
 const int n=8192,m=512;mt19937_64 gen(20261101);uniform_real_distribution<double> u(-1,1);normal_distribution<double> z(0,1);
 cout<<"distribution,targets,tolerance,build_ms,direct_ms,tree_ms,reuse_speedup,first_use_speedup,max_rel_error,max_bound_fraction,exact_pairs_fraction,groups_per_target\n";
 for(string kind:{"uniform","clustered","sheet"}){
 sources.clear();tree.clear();
 for(int i=0;i<n;i++){P p;if(kind=="uniform")p={u(gen),u(gen),u(gen)};else if(kind=="clustered"){double c=(i%2?0.65:-0.65);p={c+.06*z(gen),c+.06*z(gen),c+.06*z(gen)};}else p={u(gen),u(gen),.0001*z(gen)};sources.push_back(p);}
 double t=now();build(0,n);double setup=now()-t;
 for(string location:{"near","far"}){
 vector<P> targets;for(int j=0;j<m;j++){P p={u(gen),u(gen),u(gen)};if(location=="far")for(auto &x:p)x+=5;targets.push_back(p);}
 vector<double> ref(m);vector<double> times;
 for(int r=0;r<6;r++){t=now();for(int j=0;j<m;j++)ref[j]=direct(targets[j],0,n);double elapsed=now()-t;if(r)times.push_back(elapsed);}sort(times.begin(),times.end());double base=times[2];
 for(double tol:{1e-6,1e-3,1e-2}){
 vector<Answer> answers(m);times.clear();for(int r=0;r<6;r++){t=now();for(int j=0;j<m;j++){answers[j]=Answer();visit(0,targets[j],tol,answers[j]);}double elapsed=now()-t;if(r)times.push_back(elapsed);}sort(times.begin(),times.end());double dur=times[2];
 double err=0,bnd=0,pairs=0,groups=0;for(int j=0;j<m;j++){err=max(err,abs(answers[j].value-ref[j])/ref[j]);bnd=max(bnd,answers[j].bound/ref[j]);pairs+=answers[j].pairs;groups+=answers[j].groups;}
 cout<<setprecision(8)<<kind<<','<<location<<','<<tol<<','<<setup<<','<<base<<','<<dur<<','<<base/dur<<','<<base/(dur+setup)<<','<<err<<','<<bnd<<','<<pairs/(n*double(m))<<','<<groups/m<<'\n';
 }
 }
 }
}
