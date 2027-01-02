// Simulate adversarial arrival order. Only the data-dependency protocol
// is modeled. No claim about Ascend pipeline completion or cache behavior.
#include "sync_model.hpp"
#include "target40/v10.hpp"
#include "target40/v9_sync.hpp"
using namespace mega::v41;
constexpr unsigned PIPE_MTE2=5;
thread_local unsigned stamp;
std::atomic<unsigned> arrivals[2][32]{};
std::atomic<unsigned> lower_loaded{}, first_wv{}, first_hc{};

void signal(std::atomic<unsigned>& f) {
    f.store(stamp);
    f.notify_all();
}
void until(std::atomic<unsigned>& f) {
    for (;;) {
        unsigned n=f.load();
        if (n==stamp) return;
        assert(n<stamp);
        f.wait(n);
    }
}
void q_arrive(int pipe,unsigned id) {
    assert(ASC_IS_AIC && pipe==PIPE_FIX && (id==8 || id==9));
    signal(arrivals[id-8][asc_get_block_idx()]);
}
void q_wait(int pipe,unsigned id) {
    assert(ASC_IS_AIC && pipe==PIPE_MTE2 && (id==8 || id==9));
    for(auto& x:arrivals[id-8]) until(x);
}
#define asc_sync_inter_arrive q_arrive
#define asc_sync_inter_wait q_wait
constexpr unsigned BLOCK_N=512,kNumAICores=32,kHiddenPerSplit=640,BLOCK_H=128;
constexpr unsigned BLOCK_M=MEGA_V10_W;
constexpr bool kSingleMBlock=BLOCK_M==64;
alignas(128) uint32_t flags[64*512];
auto* mega_slots=flags;
struct Params { unsigned stride_q_b; };
struct Job { unsigned job_idx,batch_or_s_q_idx; bool is_valid() const { return batch_or_s_q_idx!=~0u; } };
unsigned get_block_idx() {return asc_get_block_idx();}
constexpr unsigned NUM_HEAD_SPLITS=1,Q_TOKENS_PER_JOB_STEP=32;
void check_jobs() {
    struct { unsigned b,s_q; } params{64,1};
    constexpr bool IS_DECODE=true;
    using OuterLoopArgs=Job;
    auto _get_outer_loop_args=[](unsigned j,unsigned row) { return Job{j,row}; };
#include "jobs.inc"
    auto a=get_first_job(), b=get_next_job(a);
    assert(a.batch_or_s_q_idx==2*get_block_idx() && b.batch_or_s_q_idx==2*get_block_idx()+1);
    assert(have_next_job(a) && !have_next_job(b) && !get_next_job(b).is_valid());
}
unsigned norm[40],sw[64],heads[64],raw[64],scale[4],output[32];
void run(int id) {
    unit=id;
    unsigned g=get_block_idx();
    check_jobs();
    for(unsigned launch=0;launch<2;++launch) {
        v10::reset(flags);
        for(unsigned l=0;l<40;++l) {
            unsigned mega_epoch=l+1;
            stamp=launch*40+mega_epoch;
            bool indexed=l==2 || l==8 || l==14 || (l>=20 && l%4==0);
            if(id<40) norm[id]=stamp;
            if(l) {
                v10::publish_input(flags,mega_epoch);
                v9::edge<v9::InputRows>();
            } else v9::edge<v9::Vector>();
            if(ASC_IS_AIC && g<28) {
                for(unsigned k_idx=0;k_idx<5120;k_idx+=256) {
                    unsigned l1_stage_idx=k_idx/256%4;
#include "input.inc"
                    for(unsigned m=0;m<8;++m) assert(norm[m*5+k_idx/1024]==stamp);
                }
            }
            join_grid(); // upstream QKV down projection
            if (id<64 && id%2) sw[2*g]=sw[2*g+1]=stamp;
            if ASC_IS_AIC {
                bool mega_heads=!indexed;
                for(unsigned n_base:{0u,16384u}) {
                    // Hold the final high-head writer until another team has loaded low heads.
                    if (MEGA_V10_Q==2 && !indexed && g==31 && n_base) until(lower_loaded);
                    heads[g+n_base/512]=stamp;
#include "arrive.inc"
                }
            }
            if(indexed) {
                v9::edge<v9::Team>();
                v9::edge<v9::Vector>();
                v9::edge<v9::Team>();
            } else v9::edge<v9::Heads>();
            if ASC_IS_AIC {
                Params params{indexed ? 36864u : 32768u};
                Job args{0,2*g};
#include "lo.inc"
                for(unsigned j=0;j<32;++j) assert(heads[j]==stamp);
                if (g==0) signal(lower_loaded);
#include "hi.inc"
                for(unsigned j=32;j<64;++j) assert(heads[j]==stamp);
            } else {
                assert(sw[2*g]==stamp && sw[2*g+1]==stamp);
                // No leader in stripes 0 and 1 should need producer 63.
                if (BLOCK_M==32 && id==63) until(first_wv);
                raw[id]=stamp;
                unsigned row=v10::transpose_start(flags,mega_epoch);
                if (row<64) {
                    assert(row==unsigned(id) && row%16==0);
                    for(unsigned j=row;j<row+16;++j) assert(raw[j]==stamp);
                    scale[row/16]=stamp;
                    v10::transpose_done(flags,mega_epoch,row);
                }
            }
            v9::edge<v9::Scales>();
            if ASC_IS_AIC {
                for(unsigned m_idx=0;m_idx<64;m_idx+=BLOCK_M) {
                    unsigned k_block_idx=0;
#include "wv.inc"
                    for(unsigned r=m_idx;r<m_idx+BLOCK_M;r+=16) assert(scale[r/16]==stamp);
                    if (g==0 && !m_idx) signal(first_wv);
                }
                cubes.arrive_and_wait(); // Wv -> O
                if(g==31) until(first_hc);
                output[g]=stamp;
            }
            v10::publish_output(flags,mega_epoch);
            v9::edge<v9::OutputCols>();
            if ASC_IS_AIV {
                unsigned h_begin_idx=(g/4)*640;
                for(unsigned h_idx=h_begin_idx;h_idx<h_begin_idx+640;h_idx+=128) {
#include "hc.inc"
                    for(unsigned n=h_idx;n<h_idx+128;++n) assert(output[n/160]==stamp);
                }
                if (!id) signal(first_hc);
            }
            join_grid(); // remaining Gate/POD protocol checked separately
        }
    }
}
int main() {
    for(auto& v:flags) v=1; // stale first-epoch values
    std::vector<std::thread> pool;
    for(int id=0;id<96;++id) pool.emplace_back(run,id);
    for(auto& t:pool) t.join();
    for(auto& f:up) assert(f.slot==0);
    for(auto& f:down) assert(f.slot==0);
}
