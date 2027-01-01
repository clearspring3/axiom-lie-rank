#include <cstdio>
#include <algorithm>
using I=__int128;
constexpr int m=2744;
static long long a[3][72][14],idx[m],y[m][m];
static I sums[m];
void emit(I x){if(x>=10)emit(x/10);putchar('0'+x%10);}
int main(){
 if(fread(a,1,sizeof a,stdin)!=sizeof a||fread(idx,1,sizeof idx,stdin)!=sizeof idx||fread(y,1,sizeof y,stdin)!=sizeof y)return 1;
 for(auto z:idx)if(z<0||z>=3024)return 2;
 // For each selected column of J, compute Y*J using its 196 possible nonzeros.
 for(int c=0;c<m;c++){
  int p=idx[c]/1008,r=idx[c]/14%72,i=idx[c]%14;
  int rows[196];I v[196];
  for(int t=0;t<196;t++){
   int b=(p+1)%3,d=(p+2)%3,h[3];h[p]=i;h[b]=t/14;h[d]=t%14;
   rows[t]=196*h[0]+14*h[1]+h[2];
   v[t]=I(a[b][r][h[b]])*a[d][r][h[d]];
  }
  for(int j=0;j<m;j++){
   I z=j==c?I(1)<<94:0;
   for(int t=0;t<196;t++)z-=v[t]*y[j][rows[t]];
   sums[j]+=z<0?-z:z;
  }
 }
 emit(*std::max_element(sums,sums+m));putchar('\n');
}
