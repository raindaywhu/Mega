// Host model only. Use the pinned scheduler and real selector, with separate
// streams per row. The extra CPU memory is NOT a proposed UB allocation.
#define MEGA_KV_HOST
#include "target40/kv_core.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

#define __gm__
#define __aicore__
#define __host_aicore__
using std::min;
constexpr unsigned ceil_div(unsigned x, unsigned n) { return (x+n-1)/n; }
#include "paged_mqa_logits.hpp"

using namespace mega::v41::kv;
using online::Word;
using Scheduler = deep_gemm::PagedMQALogitsScheduler<16,512,64,32>;

static uint16_t score(unsigned q, unsigned j) {
    // Nonnegative BF16. Many ties, with different winners on the two rows.
    return 0x3e00u + (j * (q + 1) + q) % 251;
}

int main() {
    static_assert(online::Pitch == 520 && online::Slots == 192);
    assert(online::slot(1,0,0) == online::slot(0,1,0));
    unsigned n[64], owners[64], cuts[66];
    for (unsigned q=0; q<64; ++q) {
        std::cin >> n[q];
        owners[q]=q/2;
    }
    for (auto& cut: cuts) std::cin >> cut;
    assert(std::cin);
    // 256 padded slots, with independent tags instead of v12's q+team lookup.
    std::vector<Word> partials(256 * online::Pitch);
    bool legacy[online::Slots]{};
    unsigned collisions=0;
    for (unsigned team=0; team<32; ++team) {
        Scheduler sched(team,64,n,owners,cuts,nullptr,0,4352);
        if (sched.done()) continue;
        unsigned block, base, splits, tile=0;
        while (sched.next_q_block(block,base,splits)) {
            unsigned q=sched.get_q_base(block);
            assert(q%2==0 && sched.get_num_q_tokens_in_block(block)==2);
            alignas(256) Word w[2][2][online::Scratch/8]{};
            bool active[2][2]{};
            for (unsigned i=0; i<splits; ++i) {
                unsigned off=sched.get_kv_token_offset(base,i);
                unsigned sub=((tile++ + 2)/3)&1;
                unsigned count=sched.get_num_kv_block_tokens(base,i);
                std::cout << team << ' ' << sub << ' ' << q << ' ' << off;
                for (unsigned r=0; r<2; ++r) {
                    unsigned end=sched.get_kv_token_end(q+r);
                    unsigned width=end>off ? min(count,end-off) : 0;
                    std::cout << ' ' << width;
                    if (!width) continue;
                    uint16_t logits[512];
                    for (unsigned j=0; j<512; ++j)
                        logits[j]=j<width ? score(q+r,off+j) : 0x7f80u; // poison invisible rows
                    online::feed(w[r][sub],logits,off,width,!active[r][sub],nullptr);
                    active[r][sub]=true;
                }
                std::cout << '\n';
            }
            for (unsigned r=0; r<2; ++r) for (unsigned s=0; s<2; ++s) {
                if (!active[r][s]) continue;
                auto old=online::slot(q+r,team,s)/online::Pitch;
                if (legacy[old]) ++collisions;
                legacy[old]=true;
                auto index=4*(q/2+team)+2*r+s;
                assert(index<256);
                auto* out=partials.data()+index*online::Pitch;
                assert(!out[0]);
                // Flush relative to slot zero, then install the actual query tag.
                online::flush(w[r][s],out,0,0,0);
                out[0]=q+r+1;
            }
        }
    }
    std::cout << collisions << '\n';
    // Independent host merge, since the device finish still uses row-wise cuts.
    for (unsigned q=0; q<64; ++q) {
        std::vector<unsigned> ids;
        for (unsigned j=0; j<n[q]; ++j) ids.push_back(j);
        std::stable_sort(ids.begin(),ids.end(),[q](unsigned a,unsigned b){return score(q,a)>score(q,b);});
        std::vector<Word> v;
        for (unsigned team=0; team<32; ++team) for (unsigned s=0; s<2; ++s) {
            auto* in=partials.data()+(4*(q/2+team)+2*(q%2)+s)*online::Pitch;
            if (in[0]==q+1) v.insert(v.end(),in+8,in+520);
        }
        std::sort(v.rbegin(),v.rend());
        unsigned keep=min(n[q],512u);
        assert(v.size()>=keep);
        for (unsigned j=0; j<keep; ++j) assert(~unsigned(v[j])==ids[j]);
        if (keep<512 && !v.empty()) assert(v[keep]==0);
    }
}
