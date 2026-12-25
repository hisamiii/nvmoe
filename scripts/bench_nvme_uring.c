/*
 * Read-only live SN5000S io_uring O_DIRECT ceiling benchmark on .nc16.
 * Zero writes to disk; peak RSS <= 512 MiB.
 *
 * Measures:
 *   1. Ring flags & registration (default, SINGLE|COOP, SINGLE|DEFER, REG_FILES,
 *      IOPOLL, SQPOLL, REG_BUFS within RLIMIT_MEMLOCK)
 *   2. Read size x QD sweep (128K..3.2M x QD=16..128)
 *   3. Low-QD scaling curve (QD=1,2,4,8,12,16,24,32,64 at 3.0M & 1.5M)
 *   4. Alignment & fragmentation physics (4K vs 64K vs 512K align, 2G vs 43G HMB span,
 *      contiguous large-extent vs fragmented region, chunked 512K split of 3.0M slabs)
 *   5. Multi-ring / multi-thread blk-mq scaling (1, 2, 4 rings) & sustained 10G sequential/random
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

typedef struct {
    const char *path;
    uint64_t range_start;
    uint64_t range_len;
    uint64_t align_bytes;   /* 4096, 65536, or 524288 */
    size_t   read_sz;
    size_t   chunk_sz;      /* if >0 and < read_sz, split each read into chunk_sz SQEs */
    int      qd;
    uint64_t total_bytes;
    unsigned ring_flags;
    int      reg_files;
    int      reg_bufs;
    int      sequential;
    uint64_t seed;
    /* outputs */
    int      rc;
    double   elapsed_s;
    double   gbps;
    double   p50_us;
    double   p99_us;
    uint64_t bytes_done;
} bench_cfg_t;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void *run_single_ring(void *arg) {
    bench_cfg_t *c = (bench_cfg_t *)arg;
    c->rc = 0;
    c->bytes_done = 0;

    int fd = open(c->path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) { c->rc = -errno; return NULL; }

    struct io_uring ring;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    params.flags = c->ring_flags;
    size_t io_sz = (c->chunk_sz > 0 && c->chunk_sz < c->read_sz) ? c->chunk_sz : c->read_sz;
    uint64_t chunks_per_op = (c->read_sz + io_sz - 1) / io_sz;
    int qd_ring = c->qd * (int)chunks_per_op;
    if (qd_ring < 16) qd_ring = 16;
    if (qd_ring > 512) qd_ring = 512;

    int rc = io_uring_queue_init_params((unsigned)qd_ring, &ring, &params);
    if (rc < 0) { c->rc = rc; close(fd); return NULL; }

    int use_fd = fd;
    unsigned sqe_file_flag = 0;
    if (c->reg_files) {
        rc = io_uring_register_files(&ring, &fd, 1);
        if (rc == 0) { use_fd = 0; sqe_file_flag = IOSQE_FIXED_FILE; }
    }

    int n_bufs = qd_ring;
    if (c->reg_bufs) {
        int max_b = (int)((6ULL * 1024ULL * 1024ULL) / io_sz);
        if (max_b < 1) max_b = 1;
        if (n_bufs > max_b) n_bufs = max_b;
    }
    size_t pool_bytes = (size_t)n_bufs * io_sz;
    void *pool = NULL;
    if (posix_memalign(&pool, 4096, pool_bytes) != 0 || !pool) {
        c->rc = -ENOMEM; io_uring_queue_exit(&ring); close(fd); return NULL;
    }
    memset(pool, 0, pool_bytes);

    int fixed_bufs_ok = 0;
    if (c->reg_bufs) {
        struct iovec iov = { .iov_base = pool, .iov_len = pool_bytes };
        rc = io_uring_register_buffers(&ring, &iov, 1);
        if (rc == 0) {
            fixed_bufs_ok = 1;
        } else {
            c->rc = rc; free(pool); io_uring_queue_exit(&ring); close(fd); return NULL;
        }
    }

    uint64_t align = c->align_bytes ? c->align_bytes : 4096ULL;
    uint64_t n_ops = c->total_bytes / c->read_sz;
    if (n_ops < (uint64_t)c->qd) n_ops = (uint64_t)c->qd;
    uint64_t max_off_units = (c->range_len > c->read_sz) ? ((c->range_len - c->read_sz) / align) : 1;
    if (max_off_units == 0) max_off_units = 1;

    uint64_t *offs = (uint64_t *)malloc(n_ops * sizeof(uint64_t));
    double *sub_t = (double *)malloc(n_ops * sizeof(double));
    double *lats = (double *)malloc(n_ops * sizeof(double));
    uint64_t st = c->seed ? c->seed : 0x9E3779B97F4A7C15ULL;
    uint64_t base_aligned = (c->range_start + align - 1ULL) & ~(align - 1ULL);
    for (uint64_t i = 0; i < n_ops; i++) {
        if (c->sequential) {
            uint64_t span = (c->range_len > c->read_sz) ? (c->range_len - c->read_sz) : align;
            uint64_t o = (i * c->read_sz) % span;
            offs[i] = base_aligned + (o & ~4095ULL);
        } else {
            uint64_t u = xorshift64(&st) % max_off_units;
            offs[i] = base_aligned + u * align;
        }
    }

    uint64_t total_sqes = n_ops * chunks_per_op;
    uint64_t max_in_flight = (uint64_t)c->qd * chunks_per_op;
    if (max_in_flight > (uint64_t)n_bufs) max_in_flight = (uint64_t)n_bufs;

    uint64_t next_sqe = 0, in_flight = 0, done_sqes = 0, lat_cnt = 0;
    int first_err = 0;

    double t0 = now_sec();
    while (done_sqes < total_sqes && first_err == 0) {
        int submitted_this = 0;
        while (next_sqe < total_sqes && in_flight < max_in_flight) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            uint64_t op_i = next_sqe / chunks_per_op;
            uint64_t ch_i = next_sqe % chunks_per_op;
            uint64_t off = offs[op_i] + ch_i * io_sz;
            size_t len = io_sz;
            if (ch_i * io_sz + len > c->read_sz) len = c->read_sz - ch_i * io_sz;
            void *buf = (uint8_t *)pool + (next_sqe % (uint64_t)n_bufs) * io_sz;

            if (fixed_bufs_ok) {
                io_uring_prep_read_fixed(sqe, use_fd, buf, (unsigned)len, off, 0);
            } else {
                io_uring_prep_read(sqe, use_fd, buf, (unsigned)len, off);
            }
            sqe->flags |= sqe_file_flag;
            io_uring_sqe_set_data64(sqe, op_i);
            if (ch_i == 0) sub_t[op_i] = now_sec();
            next_sqe++;
            in_flight++;
            submitted_this++;
        }

        if (submitted_this > 0 || (c->ring_flags & IORING_SETUP_IOPOLL)) {
            int s = io_uring_submit_and_wait(&ring, 1);
            if (s < 0 && s != -EINTR) { first_err = s; break; }
        } else {
            struct io_uring_cqe *cqe = NULL;
            int w = io_uring_wait_cqe(&ring, &cqe);
            if (w < 0 && w != -EINTR) { first_err = w; break; }
        }

        struct io_uring_cqe *cqe = NULL;
        unsigned head, n_reaped = 0;
        double t_now = now_sec();
        io_uring_for_each_cqe(&ring, head, cqe) {
            if (cqe->res < 0) {
                if (first_err == 0) first_err = cqe->res;
            } else {
                c->bytes_done += (uint64_t)cqe->res;
                uint64_t op_i = io_uring_cqe_get_data64(cqe);
                if (chunks_per_op == 1 && lat_cnt < n_ops) {
                    lats[lat_cnt++] = (t_now - sub_t[op_i]) * 1e6;
                }
            }
            n_reaped++;
        }
        if (n_reaped > 0) {
            io_uring_cq_advance(&ring, n_reaped);
            in_flight -= n_reaped;
            done_sqes += n_reaped;
        }
    }
    double t1 = now_sec();
    c->elapsed_s = t1 - t0;
    c->gbps = (c->elapsed_s > 0.0) ? ((double)c->bytes_done / 1e9 / c->elapsed_s) : 0.0;
    c->rc = first_err;
    if (lat_cnt > 0) {
        qsort(lats, lat_cnt, sizeof(double), cmp_double);
        c->p50_us = lats[lat_cnt / 2];
        c->p99_us = lats[(lat_cnt * 99) / 100];
    }

    free(offs); free(sub_t); free(lats);
    if (fixed_bufs_ok) io_uring_unregister_buffers(&ring);
    if (c->reg_files) io_uring_unregister_files(&ring);
    free(pool);
    io_uring_queue_exit(&ring);
    close(fd);
    return NULL;
}

static void run_mt_bench(const char *label, const char *path,
                         uint64_t range_start, uint64_t range_len, uint64_t align_b,
                         size_t read_sz, size_t chunk_sz, int qd_per_thr, int n_thr,
                         uint64_t total_bytes, unsigned flags, int reg_f, int reg_b, int seq) {
    pthread_t thrs[8];
    bench_cfg_t cfgs[8];
    double t0 = now_sec();
    for (int i = 0; i < n_thr; i++) {
        memset(&cfgs[i], 0, sizeof(cfgs[i]));
        cfgs[i].path = path;
        cfgs[i].range_start = range_start;
        cfgs[i].range_len = range_len;
        cfgs[i].align_bytes = align_b;
        cfgs[i].read_sz = read_sz;
        cfgs[i].chunk_sz = chunk_sz;
        cfgs[i].qd = qd_per_thr;
        cfgs[i].total_bytes = total_bytes / (uint64_t)n_thr;
        cfgs[i].ring_flags = flags;
        cfgs[i].reg_files = reg_f;
        cfgs[i].reg_bufs = reg_b;
        cfgs[i].sequential = seq;
        cfgs[i].seed = 0x123456789ABCDEF0ULL + (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        if (n_thr == 1) run_single_ring(&cfgs[0]);
        else pthread_create(&thrs[i], NULL, run_single_ring, &cfgs[i]);
    }
    uint64_t tot_b = 0;
    int rc = 0;
    double p50 = 0, p99 = 0;
    for (int i = 0; i < n_thr; i++) {
        if (n_thr > 1) pthread_join(thrs[i], NULL);
        tot_b += cfgs[i].bytes_done;
        if (cfgs[i].rc != 0 && rc == 0) rc = cfgs[i].rc;
        p50 += cfgs[i].p50_us / n_thr;
        if (cfgs[i].p99_us > p99) p99 = cfgs[i].p99_us;
    }
    double dt = now_sec() - t0;
    if (rc != 0) {
        printf("  %-46s | ERR rc=%d (%s)\n", label, rc, strerror(-rc));
    } else {
        double gbps = (double)tot_b / 1e9 / dt;
        printf("  %-46s | %6.3f GB/s | %5.2f GB in %.3fs | p50=%6.0fus p99=%6.0fus\n",
               label, gbps, (double)tot_b / 1e9, dt, p50, p99);
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16";
    const char *ref_sf = (argc > 2) ? argv[2]
        : "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/consolidated-00001-of-00004.safetensors";
    struct stat st;
    if (stat(path, &st) != 0) { fprintf(stderr, "stat failed\n"); return 1; }
    uint64_t file_sz = (uint64_t)st.st_size;
    uint64_t exp_start = (6ULL << 30);
    uint64_t exp_len = (file_sz > (50ULL << 30)) ? (43ULL << 30) : (file_sz - 4096);

    printf("=== CLEAN UNCONTENDED SN5000S io_uring O_DIRECT BENCHMARK (read-only) ===\n");
    printf("file=%s size=%.3f GiB | span=[%.1f..%.1f GiB]\n\n",
           path, (double)file_sz / (double)(1ULL << 30),
           (double)exp_start / (double)(1ULL << 30),
           (double)(exp_start + exp_len) / (double)(1ULL << 30));

    const uint64_t VOL = 2ULL << 30;
    const uint64_t VOL_LOW = 512ULL << 20;
    const unsigned F_COOP  = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
    const unsigned F_DEFER = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;

    printf("[1] Ring Flags & Registration (random 4K-aligned, 43 GiB span):\n");
    run_mt_bench("default (flags=0, unreg) 3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, 0, 0, 0, 0);
    run_mt_bench("SINGLE|COOP (current)    3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, F_COOP, 0, 0, 0);
    run_mt_bench("SINGLE|COOP (current)    3M QD=64",          path, exp_start, exp_len, 4096, 3*1048576, 0, 64, 1, VOL, F_COOP, 0, 0, 0);
    run_mt_bench("SINGLE|DEFER             3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, F_DEFER, 0, 0, 0);
    run_mt_bench("SINGLE|DEFER + REG_FILES 3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("SINGLE|DEFER + REG_FILES 3M QD=64",          path, exp_start, exp_len, 4096, 3*1048576, 0, 64, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("IOPOLL                   3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, IORING_SETUP_IOPOLL, 1, 0, 0);
    run_mt_bench("SQPOLL + REG_FILES       3M QD=16",          path, exp_start, exp_len, 4096, 3*1048576, 0, 16, 1, VOL, IORING_SETUP_SQPOLL, 1, 0, 0);
    run_mt_bench("SQPOLL + REG_FILES     512K QD=32",          path, exp_start, exp_len, 4096, 524288,    0, 32, 1, VOL, IORING_SETUP_SQPOLL, 1, 0, 0);
    run_mt_bench("REG_BUFS (6M cap)      512K QD=12",          path, exp_start, exp_len, 4096, 524288,    0, 12, 1, VOL, F_DEFER, 1, 1, 0);
    run_mt_bench("unreg bufs             512K QD=12",          path, exp_start, exp_len, 4096, 524288,    0, 12, 1, VOL, F_DEFER, 1, 0, 0);

    printf("\n[2] Read Size x Queue Depth Sweep (SINGLE|DEFER + REG_FILES, 43 GiB random):\n");
    size_t szs[] = { 131072, 262144, 524288, 1048576, 1572864, 3145728, 3355443 };
    const char *szn[] = { "128K", "256K", "512K", "1.0M", "1.5M", "3.0M", "3.2M" };
    int qds[] = { 16, 32, 64, 128 };
    for (int si = 0; si < 7; si++) {
        size_t rsz = (szs[si] + 4095) & ~4095ULL;
        for (int qi = 0; qi < 4; qi++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "rand %s QD=%d", szn[si], qds[qi]);
            run_mt_bench(lbl, path, exp_start, exp_len, 4096, rsz, 0, qds[qi], 1, VOL, F_DEFER, 1, 0, 0);
        }
    }

    printf("\n[3] Low-QD Scaling Curve (decode prefetch physics! 3.0M and 1.5M random, 43 GiB):\n");
    int lqds[] = { 1, 2, 4, 8, 12, 16, 24, 32, 64 };
    for (int qi = 0; qi < 9; qi++) {
        char lbl[64];
        uint64_t v = (lqds[qi] <= 4) ? VOL_LOW : VOL;
        snprintf(lbl, sizeof(lbl), "rand 3.0M QD=%d", lqds[qi]);
        run_mt_bench(lbl, path, exp_start, exp_len, 4096, 3*1048576, 0, lqds[qi], 1, v, F_DEFER, 1, 0, 0);
    }
    for (int qi = 0; qi < 6; qi++) {
        char lbl[64];
        uint64_t v = (lqds[qi] <= 4) ? VOL_LOW : VOL;
        snprintf(lbl, sizeof(lbl), "rand 1.5M QD=%d", lqds[qi]);
        run_mt_bench(lbl, path, exp_start, exp_len, 4096, 1572864, 0, lqds[qi], 1, v, F_DEFER, 1, 0, 0);
    }

    printf("\n[4] Alignment (4K vs 64K vs 512K), Chunked 512K, Multi-Ring, Span & Older File:\n");
    run_mt_bench("rand 3.0M QD=16 align=4K",                  path, exp_start, exp_len, 4096,   3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M QD=16 align=64K",                 path, exp_start, exp_len, 65536,  3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M QD=16 align=512K",                path, exp_start, exp_len, 524288, 3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 512K QD=32 align=4K",                  path, exp_start, exp_len, 4096,   524288,    0, 32, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 512K QD=32 align=512K",                path, exp_start, exp_len, 524288, 524288,    0, 32, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M split->512K QD=8  (48 SQEs)",     path, exp_start, exp_len, 4096,   3*1048576, 524288, 8,  1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M split->512K QD=12 (72 SQEs)",     path, exp_start, exp_len, 4096,   3*1048576, 524288, 12, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M split->512K QD=16 (96 SQEs)",     path, exp_start, exp_len, 4096,   3*1048576, 524288, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M split->512K QD=8  align=512K",    path, exp_start, exp_len, 524288, 3*1048576, 524288, 8,  1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("2-thr rand 512K QD=16/thr (tot 32)",        path, exp_start, exp_len, 524288, 524288,    0, 16, 2, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("4-thr rand 512K QD=16/thr (tot 64)",        path, exp_start, exp_len, 524288, 524288,    0, 16, 4, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("2-thr rand 3.0M split->512K QD=6/thr",      path, exp_start, exp_len, 524288, 3*1048576, 524288, 6,  2, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 512K QD=32 (512M span / HMB hot)",     path, exp_start, (512ULL<<20), 524288, 524288, 0, 32, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("rand 3.0M QD=16 (512M span / HMB hot)",     path, exp_start, (512ULL<<20), 524288, 3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
    run_mt_bench("seq  512K QD=32 (prefill stream, 10G)",     path, exp_start, exp_len, 524288, 524288,    0, 32, 1, (10ULL<<30), F_DEFER, 1, 0, 1);
    run_mt_bench("seq  512K QD=64 (prefill stream, 10G)",     path, exp_start, exp_len, 524288, 524288,    0, 64, 1, (10ULL<<30), F_DEFER, 1, 0, 1);
    run_mt_bench("seq  1.0M QD=32 (prefill stream, 10G)",     path, exp_start, exp_len, 524288, 1048576,   0, 32, 1, (10ULL<<30), F_DEFER, 1, 0, 1);
    run_mt_bench("seq  3.0M split->512K QD=8 (10G)",          path, exp_start, exp_len, 4096,   3*1048576, 524288, 8,  1, (10ULL<<30), F_DEFER, 1, 0, 1);
    run_mt_bench("2-thr seq 512K QD=16/thr (10G)",            path, exp_start, exp_len, 524288, 524288,    0, 16, 2, (10ULL<<30), F_DEFER, 1, 0, 1);
    struct stat st2;
    if (stat(ref_sf, &st2) == 0 && st2.st_size > (10LL << 30)) {
        printf("\n[5] Cross-File Check (older 19G safetensors shard vs freshly packed 53G .nc16):\n");
        run_mt_bench("sf01 seq  512K QD=32 (4G)",             ref_sf, 0, (16ULL<<30), 524288, 524288,    0, 32, 1, (4ULL<<30), F_DEFER, 1, 0, 1);
        run_mt_bench("sf01 rand 512K QD=32 (16G span)",       ref_sf, 0, (16ULL<<30), 524288, 524288,    0, 32, 1, VOL, F_DEFER, 1, 0, 0);
        run_mt_bench("sf01 rand 3.0M QD=16 (16G span)",       ref_sf, 0, (16ULL<<30), 4096,   3*1048576, 0, 16, 1, VOL, F_DEFER, 1, 0, 0);
        run_mt_bench("sf01 rand 3.0M split->512K QD=8",       ref_sf, 0, (16ULL<<30), 4096,   3*1048576, 524288, 8, 1, VOL, F_DEFER, 1, 0, 0);
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("\npeak_rss=%.2f MiB\n", (double)ru.ru_maxrss / 1024.0);
    return 0;
}
