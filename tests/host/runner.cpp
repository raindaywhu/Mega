#define MEGA_HOST_TEST
#include "../../csrc/dual_bank.asc"

template <class F> int run_blocks(unsigned blocks, F body) {
    for (unsigned job = 0; job < blocks; job++) {
        auto cluster = std::make_unique<host::Team>();
        std::vector<std::thread> threads;
        for (unsigned lane = 0; lane < 3; lane++) {
            threads.emplace_back([&, lane] {
                host::team = cluster.get();
                host::role = lane;
                block_idx = job;
                block_num = blocks;
                try {
                    body();
                } catch (...) {
                    std::lock_guard<std::mutex> lock(cluster->lock);
                    cluster->stopped = true;
                    cluster->cv.notify_all();
                }
            });
        }
        for (auto& thread : threads)
            thread.join();
        if (cluster->stopped)
            return 2;
        for (auto& lane : cluster->local)
            for (auto& src : lane)
                for (auto& dest : src)
                    for (bool pending : dest)
                        if (pending)
                            return 3;
        for (auto& row : cluster->flags)
            for (bool active : row)
                if (active)
                    return 3;
    }
    return 0;
}
extern "C" int mega_v41(uint16_t* q, uint16_t* kv, float* valid, float* sink, float* scratch, float* out,
                        unsigned teams, unsigned groups, unsigned rounds, float scale, unsigned overlap,
                        void*) {
    return run_blocks(teams, [&] {
        if (overlap)
            mega::attention<true>(q, kv, valid, sink, scratch, out, groups, rounds, scale);
        else
            mega::attention<false>(q, kv, valid, sink, scratch, out, groups, rounds, scale);
    });
}
extern "C" int mega_paged(uint16_t* q, uint16_t* cmp, uint16_t* win, int32_t* slots, float* sink,
                          uint16_t* zero, float* out, unsigned teams, unsigned blocks, unsigned groups,
                          unsigned count, unsigned cmp_rows, unsigned win_rows, float scale, unsigned plan,
                          unsigned rows, unsigned repeat, void*) {
    if ((rows != 8 && rows != 16 && rows != 32 && rows != 64) || !repeat || repeat > 10000 || plan > 4 || !blocks || blocks > teams)
        return 1;
    for (unsigned j = 0; j < repeat; ++j) {
        int status = run_blocks(blocks, [&] {
#define RUN(T, R)                                                                                            \
    mega::paged<mega::T, R>(q, cmp, win, slots, sink, zero, out, teams, groups, count, cmp_rows, win_rows,  \
                            scale)
#define SUBMIT(T)                                                                                            \
    do {                                                                                                     \
        if (rows == 64) {                                                                                    \
            RUN(T, 64);                                                                                      \
        } else if (rows == 32) {                                                                             \
            RUN(T, 32);                                                                                      \
        } else if (rows == 16) {                                                                             \
            RUN(T, 16);                                                                                      \
        } else {                                                                                             \
            RUN(T, 8);                                                                                       \
        }                                                                                                    \
    } while (0)
            switch (plan) {
            case 0:
                SUBMIT(Plan0);
                break;
            case 1:
                SUBMIT(Plan1);
                break;
            case 2:
                SUBMIT(Plan2);
                break;
            case 4:
                SUBMIT(Plan4);
                break;
            case 3:
                SUBMIT(Plan3);
                break;
            }
#undef SUBMIT
#undef RUN
        });
        if (status)
            return status;
    }
    return 0;
}
