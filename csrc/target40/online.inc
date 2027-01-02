// Included inside mega::v41::kv, sharing the SIMT and host phase primitives.
// One B64 decode request per index. A (query,team) interval is monotone in
// both coordinates, so q+team is unique even across empty teams and rows.
// Two AIVs have independent streams. No atomic updates or global score plane.
namespace online {
constexpr unsigned Slots=192, Pitch=520, Bytes=Slots*Pitch*8;
using Word=uint64_t;
using Buffer=KV_GM Word*;
using Local=KV_UB Word*;
// Max pending = 1023 + 512. The prefix scan uses two 256-lane banks.
constexpr unsigned Scratch=(1536+512+1)*8;
KV_FN unsigned slot(unsigned q,unsigned team,unsigned sub) {
    return ((q+team)*2+sub)*Pitch;
}
KV_FN Word candidate(uint16_t score,unsigned id) {
    return (Word(order_key(score))<<32) | (~id);
}
KV_FN void sort1024(Local w) {
    for (unsigned span=2; span<=1024; span*=2) {
        for (unsigned gap=span/2; gap; gap/=2) {
            KV_FOR(i,512) {
                unsigned a=i+(i&~(gap-1));
                Word x=w[a], y=w[a+gap];
                if ((x<y) != ((a&span)!=0)) { w[a]=y; w[a+gap]=x; }
            }
            KV_SYNC();
        }
    }
}
KV_FN void trim(Local w,unsigned n) {
    KV_FOR(i,1024) { if (i>=n) w[i]=0; }
    KV_SYNC();
    sort1024(w);
    KV_FOR(i,512) { if (i+1024<n) w[512+i]=w[1024+i]; }
    KV_SYNC();
}
KV_VF void clear(Buffer workspace,unsigned b) {
    KV_FOR(i,3) workspace[(b+64*i)*Pitch]=0;
}
// Accept whole 512-row score tiles before warmup. Thereafter retain only
// keys above the running kth. An additional compacted tail can only improve
// the threshold, so filtering with the last threshold cannot lose a winner.
KV_VF void feed(Local w,KV_UB const uint16_t* scores,unsigned base,unsigned size,bool fresh,
                KV_GM uint16_t* peaks) {
    // The pinned scheduler never splits an eight-token group across tiles.
    // L20 reuses the same BF16 values for exact token and block ranking.
    if (peaks) {
        KV_FOR(i,64) {
            unsigned start=i*8;
            if (start<size) {
                uint16_t best=scores[start];
                for (unsigned j=start+1;j<start+8 && j<size;++j)
                    if (order_key(scores[j])>order_key(best)) best=scores[j];
                peaks[base/8+i]=best;
            }
        }
        KV_SYNC();
    }
    unsigned n=fresh ? 0u : unsigned(w[2048]);
    KV_SYNC();
    if (fresh) {
        KV_FOR(i,512) w[i]=i<size ? candidate(scores[i],base+i) : 0;
        KV_SYNC();
        trim(w,512);
        n=512;
    } else {
        Word threshold=w[511];
        // Ping-pong scan. All 256 lanes participate, including tail padding.
        auto* scan=w+1536;
        KV_FOR(i,256) {
            unsigned j=2*i;
            scan[i]=unsigned(j<size && candidate(scores[j],base+j)>threshold)
                + unsigned(j+1<size && candidate(scores[j+1],base+j+1)>threshold);
        }
        KV_SYNC();
        for (unsigned gap=1,bank=0;gap<256;gap*=2,bank^=256) {
            KV_FOR(i,256) {
                scan[(bank^256)+i]=scan[bank+i]+(i>=gap ? scan[bank+i-gap] : 0);
            }
            KV_SYNC();
        }
        KV_FOR(i,256) {
            unsigned at=n+(i ? unsigned(scan[i-1]) : 0u);
            for (unsigned j=2*i;j<2*i+2 && j<size;++j) {
                Word v=candidate(scores[j],base+j);
                if (v>threshold) w[at++]=v;
            }
        }
        n+=unsigned(scan[255]);
        KV_SYNC();
    }
    if (n>=1024) { trim(w,n); n-=512; }
    KV_FOR(i,1) w[2048]=n;
    KV_SYNC();
}
KV_VF void flush(Local w,Buffer workspace,unsigned q,unsigned team,unsigned sub) {
    unsigned n=unsigned(w[2048]);
    if (n>512) trim(w,n);
    auto* out=workspace+slot(q,team,sub);
    KV_FOR(i,512) out[8+i]=w[i];
    KV_FOR(i,1) out[0]=q+1;
}
// Each partial is sorted. Merge two opposing runs with only ten compare
// phases. A zero key is padding, including when a real score is -infinity.
KV_VF void finish(Table t,unsigned b,unsigned pages,Buffer workspace,Local w) {
    KV_FOR(i,512) w[i]=0;
    KV_SYNC();
    auto* cuts=ptr<unsigned>(t,PARTITION);
    for (unsigned team=0;team<32;++team) {
        if (cuts[2*team]>b) break;
        unsigned end=cuts[2*team+2];
        if (end<b || (end==b && !cuts[2*team+3])) continue;
        for (unsigned s=0;s<2;++s) {
            auto* in=workspace+slot(b,team,s);
            if (in[0]!=b+1) continue;
            KV_FOR(i,512) w[1023-i]=in[8+i];
            KV_SYNC();
            for (unsigned gap=512;gap;gap/=2) {
                KV_FOR(i,512) {
                    unsigned a=i+(i&~(gap-1));
                    if (a<512 && w[a]<w[a+gap]) {
                        Word x=w[a]; w[a]=w[a+gap]; w[a+gap]=x;
                    }
                }
                KV_SYNC();
            }
        }
    }
    unsigned n=ptr<unsigned>(t,LENGTH)[b];
    KV_FOR(i,1) ptr<int>(t,USED)[b]=int(n<512 ? n : 512);
    KV_FOR(i,512) {
        unsigned id=~unsigned(w[i]);
        ptr<int>(t,IDS)[b*512+i]=int(id);
        ptr<int>(t,MAPPED)[b*512+i]=id<n ? int(physical(t,b,pages,id)) : -1;
    }
}
} // namespace online
