// Included inside mega::v41::kv, sharing the SIMT and host phase primitives.
// One B64 decode request per index. A (query,team) interval is monotone in
// both coordinates, so q+team is unique even across empty teams and rows.
// Two AIVs have independent streams. No atomic updates or global score plane.
namespace online {
constexpr unsigned Slots=192, Pitch=520, Bytes=Slots*Pitch*8;
using Word=uint64_t;
using Buffer=KV_GM Word*;
using Local=KV_UB Word*;
// Only the first 1024 keys are resident. Replay overflow from the live
// score tile after the sort. The two scan banks also hold n between calls.
#ifdef MEGA_KV_HOST
using Count=uint16_t __attribute__((__may_alias__));
#else
using Count=uint16_t;
#endif
constexpr unsigned Scan=128, Scratch=1024*sizeof(Word)+2*Scan*sizeof(Count);
static_assert(Scratch==8704);
KV_FN KV_UB Count* counters(Local w) {
    return reinterpret_cast<KV_UB Count*>(w+1024);
}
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
    auto* scan=counters(w);
    unsigned n=fresh ? 0u : unsigned(scan[0]);
    KV_SYNC();
    if (fresh) {
        KV_FOR(i,512) w[i]=i<size ? candidate(scores[i],base+i) : 0;
        KV_SYNC();
        trim(w,512);
        n=512;
    } else {
        Word threshold=w[511];
        // Four scores per lane. Inclusive counts never exceed 512.
        // All lanes, including those outside the scan, reach every barrier.
        KV_FOR(i,Scan) {
            unsigned count=0;
            for (unsigned j=4*i;j<4*i+4 && j<size;++j)
                count+=candidate(scores[j],base+j)>threshold;
            scan[i]=Count(count);
        }
        KV_SYNC();
        unsigned bank=0;
        for (unsigned gap=1;gap<Scan;gap*=2) {
            KV_FOR(i,Scan) {
                scan[(bank^Scan)+i]=Count(scan[bank+i]+(i>=gap ? scan[bank+i-gap] : 0));
            }
            KV_SYNC();
            bank^=Scan;
        }
        unsigned total=n+unsigned(scan[bank+Scan-1]);
        KV_FOR(i,Scan) {
            unsigned at=n+(i ? unsigned(scan[bank+i-1]) : 0u);
            for (unsigned j=4*i;j<4*i+4 && j<size && at<1024;++j) {
                Word v=candidate(scores[j],base+j);
                if (v>threshold) w[at++]=v;
            }
        }
        KV_SYNC();
        if (total>=1024) sort1024(w);
        if (total>1024) {
            // Keep the original threshold and offsets. Slots [1024,total)
            // become [512,total-512) after sorting the first 1024 keys.
            KV_FOR(i,Scan) {
                unsigned at=n+(i ? unsigned(scan[bank+i-1]) : 0u);
                if (at+4>1024) {
                    for (unsigned j=4*i;j<4*i+4 && j<size;++j) {
                        Word v=candidate(scores[j],base+j);
                        if (v>threshold) {
                            if (at>=1024) w[at-512]=v;
                            ++at;
                        }
                    }
                }
            }
            KV_SYNC();
        }
        n=total>=1024 ? total-512 : total;
    }
    KV_FOR(i,1) scan[0]=Count(n);
    KV_SYNC();
}
KV_VF void flush(Local w,Buffer workspace,unsigned q,unsigned team,unsigned sub) {
    unsigned n=unsigned(counters(w)[0]);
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
