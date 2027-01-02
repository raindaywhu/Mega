// Execute the actual generated Wv K loops. Model operand origins and packed
// pitches, not NPU timings or the floating-point behavior of MX instructions.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifndef MEGA_V12_LEAD
#define MEGA_V12_LEAD 0
#endif
using std::min;
using bfloat16_t=uint16_t;
using U=unsigned;
constexpr U BLOCK_M=64, BLOCK_N_WV=256, BLOCK_K=256, MAD_N_WV=128, MAD_K=128;
constexpr U kNumWvKBlocks=16, kNumL0Stages=2,kNumL1StagesWv=4,kNumWvSFStages=2;
constexpr U kNumWvSFKBlocks=4,MX_SF_DIVISOR=64,kBlockSFK=4,kChunkWvSFK=16;
constexpr U L0BSizeBytes=65536,kDataBlockBytes=32,kNumAIVWvL1Slots=4;
constexpr U kL2CtrlA=0,kL2CtrlB=1,kEpiM=64,kOShapeSFK=128,BLOCK_N_O=160;
constexpr U kOPrefetchStartSlot=8,kWvEpilogueSlot=9,kWvL1BSlotBase=0;
constexpr bool kAIVStreamsWv=true,kSingleMBlock=true,kSplitMidM=false;
constexpr U wv_n_idx=0,o_n_idx=0,group_idx=0,shape_m=64,num_m_tiles=1;
constexpr int PIPE_M=0, PIPE_MTE1=1, PIPE_MTE2=2, PIPE_FIX=3;
constexpr int kWvL1Full=0,kWvSFFull=4,kOSFBFull=6,kWvL1Empty=0,kWvSFEmpty=4,kL0Empty=0,kL0Full=0;
enum class asc_unit_flag_mode{ENABLE_UPDATE,ENABLE_KEEP};
enum class asc_dual_dst_mode{DUAL_DST_DISABLE};
bool events[4][4][8], credits[2][4], free_ep[2], done[2];
template<int a,int b,int count=1> void notify(U base,U slot=0){
    for(U i=0;i<count;i++){auto& e=events[a][b][base+slot+i]; assert(!e); e=true;}
}
template<int a,int b,int count=1> void wait(U base,U slot=0){
    for(U i=0;i<count;i++){auto& e=events[a][b][base+slot+i]; assert(e); e=false;}
}
template<int,int,int> void set_intra_blocks(U){}
constexpr U window=MEGA_V12_LEAD ? MEGA_V12_LEAD : 1;
U resident[2][4], activated[16][64], streams[2], loads[16][2][2], scales[16][2][2], issued, ready, dma, mx, outsf;
void wait_intra_block(int p,U lane,U stage){
    assert(p==PIPE_MTE1 && lane<2 && stage==streams[lane]%4 && !credits[lane][stage]);
    resident[lane][stage]=streams[lane]; credits[lane][stage]=true; ++streams[lane];
}
void set_intra_block(int p,U lane,U stage){
    if(p==PIPE_FIX){assert(stage==kWvEpilogueSlot && free_ep[lane] && !done[lane]); done[lane]=true; return;}
    assert(p==PIPE_MTE1 && credits[lane][stage]);credits[lane][stage]=false;
}
auto wait_mid_stage=[]<int P>(U key,U lane){
    assert(P==PIPE_FIX && key==kWvEpilogueSlot && !free_ep[lane]);free_ep[lane]=true;
};
namespace mega::v41::v10 {
constexpr unsigned Scale=104;
void await(U*,U first,U count,U step,U epoch) {
    assert(first==Scale+ready/16 && epoch==17 && step==1);
    if(ready) {
        assert(ready==32 && dma==8192*window && mx==512);
        assert(issued==(MEGA_V11_WV==1 ? 4u*window : 0u));
    }
    ready+=count*16;
}
}
U storage, *mega_slots=&storage,mega_epoch=17;
struct Tile {
    U m,n,addr=0,bytes=1;
    constexpr U offset(U i) const{return addr+i*m*n*bytes;}
    constexpr Tile operator[](U i)const{return {m,n,offset(i),bytes};}
    constexpr Tile offset_bytes(U x)const{return {m,n,addr+x,bytes};}
    Tile as_mad_aligned(U x,U y)const{return {x,y,addr,bytes};}
    Tile offset_nz_m(U) const {assert(false);return *this;}
};
template<class T> struct Buf : Tile{
    constexpr Buf(U m,U n,U addr=0):Tile{m,n,addr,sizeof(T)}{}
};
template<class T> using l0c_ptr=Buf<T>;
template<class T> using ub_ptr=Buf<T>;
constexpr Tile l1a_wv{64,256},l1b_wv{256,256},l1_sfa_wv{64,16,0,2},l1_sfb_wv{256,16,0,2};
constexpr Tile l0a{64,128},l0b_wv{128,128},l1_sfb_o{160,128,0,2};
constexpr Buf<float> l0c_wv(64,128);
constexpr Buf<bfloat16_t> ub_epi_bf16(64,128);
struct GM{
    U kind,m=0,k=0;
    GM batch(U)const{return *this;}
    GM index(U x,U y)const{return {kind,m+x,k+y};}
};
constexpr GM gm_a_wv{0},gm_sfa_wv{1},gm_sfb_wv{2},gm_sfb_o{3},gm_b_wv{4};
struct Tag{U m,k;bool operator==(const Tag&)const=default;};
Tag la[4][64],sa[2][64],sb[2],a[2],b[4];
void copy_gm_to_l1(Tile t,GM g,U m,U k,U){
    assert(!g.kind && t.m==64 && g.m+m<=ready && k==256 && g.k%256==0 && g.k<4096);
    assert(t.addr%16384==g.m*32 && t.addr/16384==g.k/256%4);
    for(U j=0;j<m;j++) {
        assert(!activated[g.k/256][g.m+j]++);
        la[t.addr/16384][g.m+j]={g.m+j,g.k};
    }
    dma+=m*k;
}
void copy_gm_to_l1_mx(Tile t,GM g,U m,U k,U){
    if(g.kind==3){assert(m==160 && k==128);++outsf;return;}
    assert(k==16 && g.k%16==0);
    if(g.kind==2){assert(m==256 && t.addr/8192==g.k/16%2);sb[t.addr/8192]={0,g.k};return;}
    assert(g.kind==1 && t.addr%2048==g.m*32 && t.addr/2048==g.k/16%2 && g.m+m<=ready);
    for(U j=0;j<m;j++)sa[t.addr/2048][g.m+j]={g.m+j,g.k};
    mx+=m*k;
}
void copy_l1_to_l0a(Tile dst,Tile src,U m,U k){
    auto tag=la[src.addr/16384][m];
    assert(m+dst.m<=ready && tag.m==m);
    a[dst.addr/8192]={m,tag.k+k};
}
void copy_l1_to_l0a_mx(Tile dst,Tile src,U m,U s,U k){
    auto tag=sa[src.addr/2048][m];
    assert(tag.m==m && k==128 && a[dst.addr/8192]==(Tag{m,(tag.k+s)*64}));
}
void copy_l1_to_l0b(Tile dst,Tile src,U n,U k){
    U j=n/128, kb=resident[j][src.addr/65536];
    assert(credits[j][kb%4] && src.addr/65536==kb%4 && dst.addr<65536);
    assert(++loads[kb][j][k/128]<=1u+(kb<MEGA_V12_LEAD));
    b[dst.addr/16384]={n,kb*256+k};
}
void copy_l1_to_l0b_mx(Tile dst,Tile src,U n,U s,U k){
    auto t=b[dst.addr/16384];
    assert(t.m==n && t.k==(sb[src.addr/8192].k+s)*64 && k==128);
    assert(++scales[t.k/256][n/128][(t.k%256)/128]<=1u+(t.k/256<MEGA_V12_LEAD));
}
// Signed integer operands and distinct power-of-two scales make every dot
// exact. Compare every output to an independent dense reference.
int x(U m,U k){return (int((m*251+k*7+k/29)%17)-8)*(1<<((k/32+m)%3));}
int w(U n,U k){return (int((n*31+k*11+k/13)%23)-11)*(1<<((k/32+n)%2));}
int sum[16384],out[64][256]; U steps[16384];bool written[64][256];
void mad(Tile c,Tile ta,Tile tb,U m,U n,U k,asc_unit_flag_mode mode,bool clear){
    Tag X=a[ta.addr/8192],W=b[tb.addr/16384];
    assert(X.k==W.k && X.m+m<=ready && clear==(!X.k) && k==128 && n==128);
    assert((mode==asc_unit_flag_mode::ENABLE_UPDATE)==(X.k+k==4096));
    ++issued;
    for(U i=0;i<m;i++)for(U j=0;j<n;j++){
        U z=c.addr/4+i*n+j;
        assert(z<16384 && steps[z]++==X.k/128);
        for(U d=0;d<k;d++)sum[z]+=x(X.m+i,X.k+d)*w(W.m+j,W.k+d);
    }
}
void copy_l0c_to_ub(Tile dst,Tile c,U m,U n,asc_dual_dst_mode,U lane){
    assert(free_ep[lane] && !done[lane] && c.m==m && n==128);
    for(U i=0;i<m;i++)for(U j=0;j<n;j++){
        U r=dst.addr/256+i,col=lane*128+j,z=c.addr/4+i*n+j;
        assert(r<64 && !written[r][col] && steps[z]==32);
        out[r][col]=sum[z];written[r][col]=true;
    }
}
int main(){
#include "loop.inc"
    wait<PIPE_M,PIPE_MTE1,2>(kL0Empty);
    wait<PIPE_MTE2,PIPE_MTE1>(kOSFBFull);
    assert(issued==(MEGA_V11_WV==1?128:64) && dma==64*4096 && mx==64*64 && outsf==1);
    for(U n=0;n<2;n++){
        assert(done[n] && streams[n]==16);
        for(bool e:credits[n])assert(!e);
        for(U j=0;j<16;j++)for(U k=0;k<2;k++){
            assert(loads[j][n][k]==1u+(j<MEGA_V12_LEAD) && scales[j][n][k]==loads[j][n][k]);
        }
    }
    for(auto& d:events)for(auto& pipe:d)for(bool e:pipe)assert(!e);
    for(U r=0;r<64;r++)for(U col=0;col<256;col++){
        int ref=0;
        for(U k=0;k<4096;k++)ref+=x(r,k)*w(col,k);
        assert(written[r][col] && out[r][col]==ref);
    }
    printf("Wv: %u MADs, 64 unique B+MX tiles, %u local loads, 16384 exact outputs\n",issued,64+4*MEGA_V12_LEAD);
}
