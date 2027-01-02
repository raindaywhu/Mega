// Device VFs and the host phase interpreter share this source. The first
// COUNT slots have the v6 ABI. Every AIV owns a single request.
namespace backbone {
enum Extra : unsigned {
    BLOCKS=COUNT, VALID, STARTS, MAP, SPLITS, COMPACT, ROW_SF,
    HISTORY, FACTORS, MODULI, ORIGINS, TAGS, CODES, SCALES, MASK, ERROR,
    EMB, EPROJ, QK, MATERIAL, FINAL_WEIGHT, RESULT, TOKEN, PACKED_MX, EMB_SF, PROJ_SF, EXTRA_COUNT
};

// Debug-only copy after Gate publication and before POD may reuse its root.
KV_VF void copy_routes(unsigned b,KV_GM const int64_t* ids,KV_GM const float* weights,
                       KV_GM int64_t* out_ids,KV_GM float* out_weights) {
    KV_FOR(i,6) {
        unsigned j=b*6+i;
        out_ids[j]=ids[j];
        out_weights[j]=weights[j];
    }
}

// L20 projects KV and index weights, later refresh layers project only
// index weights. Unlike C2, the C1 producer has no ring or pooling gate.
KV_VF void index_row(Table t,unsigned b,unsigned pages,unsigned pitch,unsigned ipitch,
                     KV_GM const float* projected, KV_GM const uint16_t* q,
                     KV_GM const float* rotations,KV_GM const int32_t* positions,
                     bool first,Scratch tmp) {
    auto* row=projected+b*(first ? 544 : 32);
    pack_query(t,b,row+(first ? 512 : 0),q,rotations,positions,first ? QSF : unsigned(ROW_SF));
    if (first) {
        KV_FOR(i,512) tmp[i]=rounded(row[i]);
        KV_SYNC();
        publish_latent(t,b,pages,pitch,ipitch,1.e-6f,tmp);
    }
}

template<unsigned Size>
KV_FN void sort_desc(online::Local w) {
    for (unsigned span=2;span<=Size;span*=2)
        for (unsigned gap=span/2;gap;gap/=2) {
            KV_FOR(i,Size/2) {
                unsigned a=i+(i&~(gap-1));
                auto x=w[a],y=w[a+gap];
                if ((x<y)!=((a&span)!=0)) { w[a]=y; w[a+gap]=x; }
            }
            KV_SYNC();
        }
}

// Top2048 of maxima, not blocks that happen to contain the top 512 tokens.
// A final logical sort makes a selected partial block the very last one.
KV_VF void candidates(Table t,unsigned b,unsigned pages,unsigned stride,online::Local w,bool compact) {
    unsigned n=ptr<unsigned>(t,LENGTH)[b], count=(n+7)/8;
    auto* logits=ptr<uint16_t>(t,LOGITS)+b*(compact ? stride/8 : stride);
    auto* blocks=ptr<int>(t,BLOCKS)+b*2048;
    if (count>2048) {
        KV_FOR(i,2048) w[i]=0;
        KV_SYNC();
        for (unsigned base=0;base<count;base+=2048) {
            KV_FOR(i,2048) {
                unsigned id=base+i;
                uint64_t best=0;
                if (compact) {
                    if (id<count) best=online::candidate(logits[id],id);
                } else for (unsigned j=id*8;j<n && j<id*8+8;++j) {
                    auto v=online::candidate(logits[j],id);
                    if (v>best) best=v;
                }
                w[2048+i]=best;
            }
            KV_SYNC();
            sort_desc<4096>(w);
        }
        KV_FOR(i,2048) w[i]=unsigned(w[i]);
        KV_SYNC();
        sort_desc<2048>(w);
    }
    unsigned keep=count>2048 ? 2048 : count;
    KV_FOR(i,2048) {
        unsigned id=count>2048 ? ~unsigned(w[i]) : i;
        blocks[i]=i<keep ? int(id) : -1;
        // Padded blocks read only an allocated row. No invalid addresses
        // enter the upstream SIMT gather. Exclude padding before selection.
        ptr<unsigned>(t,STARTS)[b*2048+i]=physical(t,b,pages,i<keep ? id*8 : 0);
        if (i==0) {
            bool tail=count<=2048 || ~unsigned(w[2047])==count-1;
            ptr<unsigned>(t,VALID)[b]=keep*8-(tail ? count*8-n : 0);
        }
    }
}
KV_VF void restore(Table t,unsigned b,unsigned pages,unsigned stride,KV_UB uint32_t* scratch) {
    select_impl(t,b,pages,0,stride,scratch,false,ptr<int>(t,BLOCKS)+b*2048,ptr<unsigned>(t,VALID)[b]);
}

using BF=KV_GM uint16_t*;
using FP=KV_GM float*;
KV_FN float post(BF h,BF x,FP mix,FP comb,unsigned b,unsigned r,unsigned i) {
    float a=0;
    for (unsigned k=0;k<4;++k) a+=bf16(h[(b*4+k)*5120+i])*comb[b*16+k*4+r];
    return rounded(a+mix[b*4+r]*bf16(x[b*5120+i]));
}

// The read-only tagged cache contains raw INT8 or MXFP8 rows with group-32
// scales, never projected K/V. Both layers read the same pre-step history.
// Preserve collective participation on a miss. Reject the entire step
// using the per-request error tensor afterwards.
KV_VF void lookup(Table t,unsigned b,unsigned slot,KV_UB unsigned* slots) {
    auto* history=ptr<uint32_t>(t,HISTORY)+b*3;
    auto* factor=ptr<uint64_t>(t,FACTORS);
    auto* mod=ptr<uint32_t>(t,MODULI);
    auto* origin=ptr<uint32_t>(t,ORIGINS);
    auto* tags=ptr<int>(t,TAGS);
    auto* rows=ptr<uint16_t>(t,EMB)+b*6144;
    const bool packed=ptr<int>(t,PACKED_MX)[0]!=0;
    bool blocked=ptr<int>(t,MASK)[b]!=0;
    // One hash and tag probe per head. The 256 channels then gather
    // using the resolved slot, including on misses and masked requests.
    KV_FOR(head,24) {
        uint64_t x=uint64_t(ptr<uint32_t>(t,TOKEN)[b])*factor[0];
        for (unsigned k=0;k<=head/8;++k) x^=uint64_t(history[k])*factor[k+1];
        unsigned id=unsigned(x%mod[head])+origin[head];
        unsigned p=(id*2654435761u)>>20;
        for (unsigned k=0;k<4096 && tags[p]!=-1 && unsigned(tags[p])!=id;++k) p=(p+1)&4095u;
        bool ok=unsigned(tags[p])==id;
        if (ok && ptr<int>(t,PACKED_MX)[1]) {
            p=unsigned(tags[4096+p]);
            ok=p<1536 && p<unsigned(ptr<int>(t,PACKED_MX)[2]);
        }
        ptr<int>(t,ERROR)[(slot*64+b)*24+head]=ok || blocked ? 0 : int(id+1);
        slots[head]=ok && !blocked ? p : 4096u;
    }
    KV_SYNC();
    KV_FOR(i,6144) {
        unsigned p=slots[i/256];
        bool ok=p<4096;
        if (packed) {
            ptr<uint8_t>(t,EMB)[b*6144+i]=ok ? ptr<uint8_t>(t,CODES)[p*256+i%256] : 0;
            if (!(i%64)) ptr<uint16_t>(t,EMB_SF)[(i/64)*64+b]=
                ok ? ptr<uint16_t>(t,SCALES)[p*4+(i%256)/64] : 0x7f7f;
        } else {
            rows[i]=ok ? round_bf(float(ptr<int8_t>(t,CODES)[p*256+(i%256)])*
                                                ptr<float>(t,SCALES)[p*8+(i%256)/32]) : 0;
        }
    }
}
KV_FN void reduce256(Scratch tmp) {
    KV_SYNC();
    for (unsigned gap=128;gap;gap/=2) {
        KV_FOR(i,gap) tmp[i]+=tmp[i+gap];
        KV_SYNC();
    }
}

KV_VF void inject(Table t,unsigned b,BF h,BF x,FP mix,FP comb,Scratch tmp) {
    auto* proj=ptr<float>(t,EPROJ)+b*25600;
    auto* y=ptr<uint16_t>(t,MATERIAL)+b*20480;
    for (unsigned r=0;r<4;++r) {
        KV_FOR(i,256) {
            float dot=0,xx=0,kk=0;
            for (unsigned j=i;j<5120;j+=256) {
                unsigned d=r*5120+j;
                float a=post(h,x,mix,comb,b,r,j), k=rounded(proj[d]);
                tmp[768+j]=a;
                xx+=a*a; kk+=k*k; dot+=a*k*ptr<float>(t,QK)[d];
            }
            tmp[i]=dot; tmp[256+i]=xx; tmp[512+i]=kk;
        }
        reduce256(tmp); reduce256(tmp+256); reduce256(tmp+512);
        float s=tmp[0]/sqrtf(tmp[256]/5120+1.e-6f)/sqrtf(tmp[512]/5120+1.e-6f)/sqrtf(5120.f);
        float mag=sqrtf(absolute(s)<1.e-6f ? 1.e-6f : absolute(s));
        float gate=ptr<int>(t,MASK)[b] ? 0.f : 1.f/(1.f+expf((bits(s)>>31) ? mag : -mag));
        KV_FOR(j,5120) y[r*5120+j]=round_bf(tmp[768+j]+gate*rounded(proj[20480+j]));
        KV_SYNC();
    }
}

// L39 has no next attention mix. Collapse with its FFN pre and apply the
// final RMS gamma. Commit history once, after both Engram reads.
KV_VF void collapse(Table t,unsigned b,BF h,BF x,FP pre,FP mix,FP comb,Scratch tmp) {
    KV_FOR(i,256) {
        float ss=0;
        for (unsigned j=i;j<5120;j+=256) {
            float v=0;
            for (unsigned r=0;r<4;++r) {
                float a=post(h,x,mix,comb,b,r,j);
                ptr<uint16_t>(t,MATERIAL)[(b*4+r)*5120+j]=round_bf(a);
                v+=a*pre[b*4+r];
            }
            v=rounded(v);
            tmp[256+j]=v;
            ss+=v*v;
        }
        tmp[i]=ss;
    }
    reduce256(tmp);
    float inv=1.f/sqrtf(tmp[0]/5120+1.e-6f);
    KV_FOR(i,5120) ptr<uint16_t>(t,RESULT)[b*5120+i]=
        round_bf(tmp[256+i]*inv*bf16(ptr<uint16_t>(t,FINAL_WEIGHT)[i]));
    KV_FOR(i,1) {
        auto* p=ptr<unsigned>(t,HISTORY)+b*3;
        p[2]=p[1]; p[1]=p[0]; p[0]=ptr<unsigned>(t,TOKEN)[b];
    }
}
} // namespace backbone
