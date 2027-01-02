extern "C" void replay40(uintptr_t* data,unsigned cols,unsigned r,uint32_t* packed,unsigned bytes,uint64_t* partial) {
    using namespace mega::v41;
    edges=0;
    for (auto& i:scope) i=0;
    rows=data; width=cols; rank=r;
    layer=total=joins=exps=gates=projections=online_count=first_count=reuses=engram=full_c1=refreshes=0;
    assert(mega_backbone40(packed,bytes,partial,kv::online::Bytes,nullptr)==0);
    assert(layer==40 && exps==40 && gates==40 && projections==40 && online_count==3);
    assert(first_count==1 && reuses==3 && engram==2 && full_c1==1 && refreshes==4);
    int captures=cols==128 ? 40 : 0;
    if (MEGA_V9_SYNC==0) assert(joins==319-MEGA_V9_AHEAD+captures);
    else {
        assert(joins==80-40*bool(MEGA_V10_Q)-40*bool(MEGA_V10_W)+(MEGA_V9_SYNC<3 ? 40 : 0)+captures);
        assert(scope[v9::Heads]==32*bool(MEGA_V10_Q) && scope[v9::Scales]==40*bool(MEGA_V10_W));
        assert(scope[v9::InputRows]==39*(MEGA_V10_HC==2));
        assert(scope[v9::OutputCols]==40*bool(MEGA_V10_HC));
        assert(scope[v9::Vector]==102+8*bool(MEGA_V10_Q)-39*(MEGA_V10_HC==2)-2*MEGA_V9_AHEAD+(MEGA_V9_SYNC==1 ? 40 : 0));
        assert(scope[v9::Cube]==40*(!MEGA_V10_HC) && scope[v9::Team]==16+MEGA_V9_AHEAD);
        assert(scope[v9::Ticket]==(MEGA_V9_SYNC>=2 ? 40 : 0));
        assert(scope[v9::LocalRelease]==(MEGA_V9_SYNC==3 ? 40 : 0) && scope[v9::Tail]==1);
    }
    for (unsigned g=0;g<32;++g)
        for (unsigned i=0;i<2;++i) assert(v9::flash_row(g,i)==((MEGA_V10_Q||MEGA_V10_W) ? 2*g+i : g+32*i));
    int refresh=0;
    for(int l=0;l<40;l++) {
        if (full::indexed(l)) refresh=l;
        auto z=row(l)+kv::backbone::EXTRA_COUNT;
        assert(q[l].q==p[l].q && q[l].num_slots==8192 && p[l].num_blocks==64);
        assert(uintptr_t(q[l].wa)==z[2] && uintptr_t(w[l].o)==z[22]);
        assert(p[l].stride_q_b==(full::indexed(l) ? 36864 : 32768));
        assert(uintptr_t(p[l].kv)==row(l)[kv::SWA] && uintptr_t(q[l].cache)==row(l)[kv::SWA]);
        for(int j=0;j<l;j++) assert(q[l].cache!=q[j].cache);
        auto src=l>=20 ? 20 : l>=14 ? 14 : l>=8 ? 8 : 2;
        assert(uintptr_t(p[l].extra_kv)==row(src)[kv::LONG_KV]);
        assert(uintptr_t(p[l].extra_indices)==row(refresh)[kv::MAPPED]);
        assert(uintptr_t(p[l].extra_topk_length)==row(refresh)[kv::USED]);
    }
}
