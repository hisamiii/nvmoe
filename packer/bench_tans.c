#define _POSIX_C_SOURCE 200809L
#include "tans_codec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    /* 1. BF16 wave64 row-major pack/decode benchmark (4096 x 3072) */
    const size_t n = 4096U, k = 3072U;
    uint16_t *bf16 = (uint16_t *)malloc(n * k * sizeof(uint16_t));
    uint8_t *exps = (uint8_t *)malloc(n * k);
    uint32_t rng = 0xCAFEBABEU;
    for (size_t i = 0; i < n * k; i++) {
        rng = rng * 1664525U + 1013904223U;
        uint8_t exp = (uint8_t)(118U + ((rng >> 29) & 3U));
        uint8_t sm = (uint8_t)(rng & 0xFFU);
        exps[i] = exp;
        bf16[i] = (uint16_t)(((uint32_t)(sm & 0x80U) << 8) | ((uint32_t)exp << 7) | (sm & 0x7FU));
    }

    tans_table_t tbl;
    if (tans_build_table_from_bytes(&tbl, exps, n * k, 256, NC16_TABLE_LOG, NC16_MIN_FREQ) != 0) {
        fprintf(stderr, "build bf16 table failed\n");
        return 1;
    }

    int32_t *meta = (int32_t *)malloc(n * 3U * sizeof(int32_t));
    size_t cap = tans_w64_bf16_stream_bound(n, k);
    uint32_t *stream = (uint32_t *)malloc(cap * sizeof(uint32_t));
    size_t sm_bytes = ((n + 63U) / 64U) * (k / 16U) * 64U * 16U;
    uint8_t *sm = (uint8_t *)malloc(sm_bytes);
    size_t sw = 0;

    double t0 = now_sec();
    int rc = tans_pack_bf16_w64(&tbl, bf16, n, k, meta, stream, cap, &sw, sm);
    double t1 = now_sec();
    if (rc != 0) { fprintf(stderr, "pack bf16 failed rc=%d\n", rc); return 1; }

    uint16_t *rec = (uint16_t *)malloc(n * k * sizeof(uint16_t));
    double t2 = now_sec();
    rc = tans_decode_bf16_w64(&tbl, n, k, meta, stream, sw, sm, rec);
    double t3 = now_sec();
    if (rc != 0 || memcmp(rec, bf16, n * k * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "bf16 round-trip mismatch rc=%d\n", rc);
        return 1;
    }

    double raw_mb = (double)(n * k * 2U) / (1024.0 * 1024.0);
    double enc_mb = (double)(n * 12U + sw * 4U + sm_bytes) / (1024.0 * 1024.0);
    printf("BF16 w64 (table_log=%u): raw=%.2f MiB -> packed=%.2f MiB (%.3fx) | pack=%.2f GB/s | dec=%.2f GB/s EXACT\n",
           NC16_TABLE_LOG, raw_mb, enc_mb, raw_mb / enc_mb,
           (double)(n * k * 2U) / (t1 - t0) / 1e9,
           (double)(n * k * 2U) / (t3 - t2) / 1e9);

    free(bf16); free(exps); free(meta); free(stream); free(sm); free(rec);
    return 0;
}
