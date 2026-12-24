#define _POSIX_C_SOURCE 200809L
#include "tans_codec.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct worker_arg {
    const tans_table_t *tbl;
    const uint8_t *enc;
    size_t enc_len;
    const uint8_t *sm_raw; /* NULL for non-BF16 */
    uint8_t *dst;
    size_t dst_cap;
    size_t n_syms;
    int mode; /* 0=dtable32 byte, 1=dtable16 nib, 2=nib_packed, 3=bf16_join */
    int iters;
    size_t ok_syms;
    pthread_barrier_t *bar;
} worker_arg_t;

static void *worker_fn(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    pthread_barrier_wait(w->bar);
    size_t got = 0;
    for (int it = 0; it < w->iters; it++) {
        if (w->mode == 0) {
            got = tans_decode_8way(w->tbl, w->enc, w->enc_len, w->dst, w->dst_cap);
        } else if (w->mode == 1) {
            got = tans_decode_8way_nibble16(w->tbl, w->enc, w->enc_len, w->dst, w->dst_cap);
        } else if (w->mode == 2) {
            got = tans_decode_8way_nibble_packed(w->tbl, w->enc, w->enc_len, w->dst, w->dst_cap);
        } else if (w->mode == 3) {
            got = nc16_decode_bf16_fused(w->tbl, w->enc, w->enc_len, w->sm_raw, w->n_syms,
                                         (uint16_t *)w->dst);
        }
    }
    w->ok_syms = got;
    return NULL;
}

static void bench_mode(const char *label, const tans_table_t *tbl,
                       const uint8_t *raw_ref, const uint8_t *enc, size_t enc_len,
                       const uint8_t *sm_raw, size_t n_syms, size_t out_bytes_per_iter,
                       int mode, int iters, int n_threads) {
    size_t dst_cap = (mode == 3) ? (n_syms * 3U) : ((mode == 2) ? ((n_syms + 1U) / 2U) : n_syms);
    worker_arg_t *args = (worker_arg_t *)calloc((size_t)n_threads, sizeof(worker_arg_t));
    pthread_t *ths = (pthread_t *)calloc((size_t)n_threads, sizeof(pthread_t));
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)n_threads + 1U);

    for (int t = 0; t < n_threads; t++) {
        args[t].tbl = tbl;
        args[t].enc = enc;
        args[t].enc_len = enc_len;
        args[t].sm_raw = sm_raw;
        args[t].dst = (uint8_t *)malloc(dst_cap + 64U);
        args[t].dst_cap = dst_cap;
        args[t].n_syms = n_syms;
        args[t].mode = mode;
        args[t].iters = iters;
        args[t].bar = &bar;
        pthread_create(&ths[t], NULL, worker_fn, &args[t]);
    }

    pthread_barrier_wait(&bar);
    double t0 = now_sec();
    for (int t = 0; t < n_threads; t++) pthread_join(ths[t], NULL);
    double dt = now_sec() - t0;
    pthread_barrier_destroy(&bar);

    /* Verify exact match on thread 0 output */
    int ok = (args[0].ok_syms == n_syms);
    if (ok && mode == 0) {
        ok = (memcmp(args[0].dst, raw_ref, n_syms) == 0);
    } else if (ok && mode == 1) {
        ok = (memcmp(args[0].dst, raw_ref, n_syms) == 0);
    } else if (ok && mode == 2) {
        uint8_t *check_packed = (uint8_t *)malloc((n_syms + 1U) / 2U);
        nc16_mxfp4_pack_nibbles(raw_ref, check_packed, n_syms);
        ok = (memcmp(args[0].dst, check_packed, (n_syms + 1U) / 2U) == 0);
        free(check_packed);
    } else if (ok && mode == 3) {
        uint16_t *check_bf16 = (uint16_t *)malloc(n_syms * 2U);
        nc16_bf16_join(raw_ref, sm_raw, check_bf16, n_syms);
        ok = (memcmp(args[0].dst, check_bf16, n_syms * 2U) == 0);
        free(check_bf16);
    }

    double gbps = ((double)out_bytes_per_iter * (double)iters * (double)n_threads) / dt / 1e9;
    double gsyms = ((double)n_syms * (double)iters * (double)n_threads) / dt / 1e9;
    printf("  %-34s %dT: %6.2f GB/s  (%5.2f Gsym/s)  ratio=%.3fx  %s\n",
           label, n_threads, gbps, gsyms,
           (double)out_bytes_per_iter / (double)enc_len,
           ok ? "EXACT" : "FAIL!");

    for (int t = 0; t < n_threads; t++) free(args[t].dst);
    free(args);
    free(ths);
}

int main(int argc, char **argv) {
    /* Optional CLI args: --mxfp4 <raw_w1_or_w2_file> <raw_bytes>  --bf16 <raw_bf16_file> <raw_bytes> */
    const char *mxfp4_path = NULL;
    const char *bf16_path = NULL;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--mxfp4") == 0) mxfp4_path = argv[++i];
        else if (strcmp(argv[i], "--bf16") == 0) bf16_path = argv[++i];
    }

    const size_t n_bytes_syn = 16U * 1024U * 1024U;
    uint8_t *mxfp4_raw = NULL;
    size_t mxfp4_bytes = 0;
    if (mxfp4_path) {
        FILE *f = fopen(mxfp4_path, "rb");
        if (!f) { perror("open mxfp4"); return 1; }
        fseek(f, 0, SEEK_END);
        mxfp4_bytes = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        mxfp4_raw = (uint8_t *)malloc(mxfp4_bytes);
        if (fread(mxfp4_raw, 1, mxfp4_bytes, f) != mxfp4_bytes) { fclose(f); return 1; }
        fclose(f);
    } else {
        mxfp4_bytes = 4U * 1024U * 1024U;
        mxfp4_raw = (uint8_t *)malloc(mxfp4_bytes);
        uint32_t rng = 0x12345678U;
        for (size_t i = 0; i < mxfp4_bytes; i++) {
            rng = rng * 1664525U + 1013904223U;
            uint8_t lo = (uint8_t)((rng >> 28) & 0x0FU);
            if (lo == 8) lo = 0;
            uint8_t hi = (uint8_t)((rng >> 20) & 0x0FU);
            if (hi == 8) hi = 0;
            mxfp4_raw[i] = (uint8_t)(lo | (hi << 4));
        }
    }

    size_t n_nib = mxfp4_bytes * 2U;
    uint8_t *nibs = (uint8_t *)malloc(n_nib);
    uint32_t neg0 = nc16_mxfp4_unpack_canon(mxfp4_raw, nibs, mxfp4_bytes);
    tans_table_t tbl_nib;
    if (tans_build_table_from_bytes(&tbl_nib, nibs, n_nib, 16, NC16_TABLE_LOG) != 0) {
        fprintf(stderr, "build nibble table failed\n");
        return 1;
    }
    size_t enc_cap = tans_compress_bound(n_nib, NC16_TABLE_LOG);
    uint8_t *enc_nib = (uint8_t *)malloc(enc_cap);
    double te0 = now_sec();
    size_t enc_nib_len = tans_encode_8way(&tbl_nib, nibs, n_nib, enc_nib, enc_cap);
    double te1 = now_sec();
    printf("MXFP4 nibbles: raw=%.2f MiB (neg0=%u), enc=%.2f MiB (%.3fx), encode=%.2f GB/s\n",
           (double)mxfp4_bytes / (1024.0 * 1024.0), neg0,
           (double)enc_nib_len / (1024.0 * 1024.0),
           (double)mxfp4_bytes / (double)enc_nib_len,
           (double)n_nib / (te1 - te0) / 1e9);

    int iters = (n_nib > 16U * 1024U * 1024U) ? 20 : 80;
    bench_mode("nibble dtable32 (1B/sym out)", &tbl_nib, nibs, enc_nib, enc_nib_len, NULL, n_nib, n_nib, 0, iters, 1);
    bench_mode("nibble dtable16 (4K LUT, 1B/sym)", &tbl_nib, nibs, enc_nib, enc_nib_len, NULL, n_nib, n_nib, 1, iters, 1);
    bench_mode("nibble packed  (2 sym -> 1B)", &tbl_nib, nibs, enc_nib, enc_nib_len, NULL, n_nib, mxfp4_bytes, 2, iters, 1);
    bench_mode("nibble dtable32 (1B/sym out)", &tbl_nib, nibs, enc_nib, enc_nib_len, NULL, n_nib, n_nib, 0, iters, 2);
    bench_mode("nibble packed  (2 sym -> 1B)", &tbl_nib, nibs, enc_nib, enc_nib_len, NULL, n_nib, mxfp4_bytes, 2, iters, 2);

    /* Byte-level MXFP4 (2 nibbles as 1 8-bit symbol) comparison */
    uint8_t *mxfp4_canon = (uint8_t *)malloc(mxfp4_bytes);
    nc16_mxfp4_pack_nibbles(nibs, mxfp4_canon, n_nib);
    tans_table_t tbl_mbyte;
    if (tans_build_table_from_bytes(&tbl_mbyte, mxfp4_canon, mxfp4_bytes, 256, NC16_TABLE_LOG) == 0) {
        size_t enc_mb_cap = tans_compress_bound(mxfp4_bytes, NC16_TABLE_LOG);
        uint8_t *enc_mb = (uint8_t *)malloc(enc_mb_cap);
        size_t enc_mb_len = tans_encode_8way(&tbl_mbyte, mxfp4_canon, mxfp4_bytes, enc_mb, enc_mb_cap);
        bench_mode("mxfp4 byte256  (1 sym -> 1B)", &tbl_mbyte, mxfp4_canon, enc_mb, enc_mb_len, NULL, mxfp4_bytes, mxfp4_bytes, 0, iters, 1);
        bench_mode("mxfp4 byte256  (1 sym -> 1B)", &tbl_mbyte, mxfp4_canon, enc_mb, enc_mb_len, NULL, mxfp4_bytes, mxfp4_bytes, 0, iters, 2);
        free(enc_mb);
    }

    /* BF16 exponent + raw sign/mantissa benchmark */
    size_t bf16_bytes = n_bytes_syn;
    uint16_t *bf16_raw = NULL;
    if (bf16_path) {
        FILE *f = fopen(bf16_path, "rb");
        if (!f) { perror("open bf16"); return 1; }
        fseek(f, 0, SEEK_END);
        bf16_bytes = (size_t)ftell(f);
        bf16_bytes &= ~1ULL;
        fseek(f, 0, SEEK_SET);
        bf16_raw = (uint16_t *)malloc(bf16_bytes);
        if (fread(bf16_raw, 1, bf16_bytes, f) != bf16_bytes) { fclose(f); return 1; }
        fclose(f);
    } else {
        bf16_raw = (uint16_t *)malloc(bf16_bytes);
        uint32_t rng = 0xCAFEBABEU;
        for (size_t i = 0; i < bf16_bytes / 2U; i++) {
            rng = rng * 1664525U + 1013904223U;
            uint8_t exp = (uint8_t)(118U + ((rng >> 29) & 3U));
            uint8_t sm = (uint8_t)(rng & 0xFFU);
            bf16_raw[i] = (uint16_t)(((sm & 0x80U) << 8) | ((uint16_t)exp << 7) | (sm & 0x7FU));
        }
    }
    size_t n_bf16 = bf16_bytes / 2U;
    uint8_t *exp_arr = (uint8_t *)malloc(n_bf16);
    uint8_t *sm_arr = (uint8_t *)malloc(n_bf16);
    nc16_bf16_split(bf16_raw, exp_arr, sm_arr, n_bf16);
    tans_table_t tbl_exp;
    if (tans_build_table_from_bytes(&tbl_exp, exp_arr, n_bf16, 256, NC16_TABLE_LOG) != 0) {
        fprintf(stderr, "build bf16 exp table failed\n");
        return 1;
    }
    size_t enc_exp_cap = tans_compress_bound(n_bf16, NC16_TABLE_LOG);
    uint8_t *enc_exp = (uint8_t *)malloc(enc_exp_cap);
    size_t enc_exp_len = tans_encode_8way(&tbl_exp, exp_arr, n_bf16, enc_exp, enc_exp_cap);
    printf("BF16 exp: raw=%.2f MiB, enc_exp=%.2f MiB + raw_sm=%.2f MiB (%.3fx total)\n",
           (double)bf16_bytes / (1024.0 * 1024.0),
           (double)enc_exp_len / (1024.0 * 1024.0),
           (double)n_bf16 / (1024.0 * 1024.0),
           (double)bf16_bytes / (double)(enc_exp_len + n_bf16));

    int biters = (n_bf16 > 8U * 1024U * 1024U) ? 16 : 60;
    bench_mode("bf16 exp dtable32 (exp only)", &tbl_exp, exp_arr, enc_exp, enc_exp_len, NULL, n_bf16, n_bf16, 0, biters, 1);
    bench_mode("bf16 exp+join (full BF16 out)", &tbl_exp, exp_arr, enc_exp, enc_exp_len, sm_arr, n_bf16, bf16_bytes, 3, biters, 1);
    bench_mode("bf16 exp+join (full BF16 out)", &tbl_exp, exp_arr, enc_exp, enc_exp_len, sm_arr, n_bf16, bf16_bytes, 3, biters, 2);

    free(mxfp4_raw);
    free(mxfp4_canon);
    free(nibs);
    free(enc_nib);
    free(bf16_raw);
    free(exp_arr);
    free(sm_arr);
    free(enc_exp);
    return 0;
}
