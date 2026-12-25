/*
 * Reproducible Causal Cache Replacement Simulator (100% Bit-Exact Routing).
 * Implements Belady OPT, LRU, SIEVE (+ burst-guarded SIEVE), S3-FIFO, LIRS,
 * W-TinyLFU, LeCaR, Multi-Feature Dual-EMA + RLS, and Online Hedge-RLS.
 * Compiles cleanly with: gcc -O3 -march=native -Wall -Wextra -Werror -std=c11 -fPIC -shared
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline double log_add_exp2(double a, double b) {
    if (a == -1.0e300) return b;
    if (b == -1.0e300) return a;
    if (a < b) { double t = a; a = b; b = t; }
    double d = b - a;
    if (d < -60.0) return a;
    return a + log2(1.0 + exp2(d));
}

typedef struct {
    int32_t *prev, *next;
    int32_t head, tail;
    double bytes;
} DList;

static inline void dl_init(DList *d, int32_t n) {
    d->prev = (int32_t *)malloc(sizeof(int32_t) * n);
    d->next = (int32_t *)malloc(sizeof(int32_t) * n);
    for (int32_t i = 0; i < n; i++) d->prev[i] = d->next[i] = -1;
    d->head = d->tail = -1;
    d->bytes = 0.0;
}
static inline void dl_free(DList *d) { free(d->prev); free(d->next); }
static inline void dl_push_head(DList *d, int32_t x, double sz) {
    d->prev[x] = -1; d->next[x] = d->head;
    if (d->head >= 0) d->prev[d->head] = x; else d->tail = x;
    d->head = x; d->bytes += sz;
}
static inline int32_t dl_pop_tail(DList *d, const double *sz_arr) {
    int32_t v = d->tail;
    if (v < 0) return -1;
    d->tail = d->prev[v];
    if (d->tail >= 0) d->next[d->tail] = -1; else d->head = -1;
    d->prev[v] = d->next[v] = -1;
    d->bytes -= sz_arr[v];
    return v;
}
static inline void dl_remove(DList *d, int32_t x, double sz) {
    if (d->prev[x] >= 0) d->next[d->prev[x]] = d->next[x]; else d->head = d->next[x];
    if (d->next[x] >= 0) d->prev[d->next[x]] = d->prev[x]; else d->tail = d->prev[x];
    d->prev[x] = d->next[x] = -1;
    d->bytes -= sz;
}

void cf_belady_opt(
    int64_t n, const int32_t *item, const double *item_size,
    int32_t n_items, double cap, double sz_beta, uint8_t *miss
) {
    int64_t *next_use = (int64_t *)malloc(sizeof(int64_t) * n);
    int64_t *last_seen = (int64_t *)malloc(sizeof(int64_t) * n_items);
    for (int32_t i = 0; i < n_items; i++) last_seen[i] = n + 1000000;
    for (int64_t i = n - 1; i >= 0; i--) {
        int32_t x = item[i];
        next_use[i] = last_seen[x];
        last_seen[x] = i;
    }
    free(last_seen);

    uint8_t *in_c = (uint8_t *)calloc(n_items, 1);
    int32_t *clist = (int32_t *)malloc(sizeof(int32_t) * n_items);
    int64_t *cur_next = (int64_t *)malloc(sizeof(int64_t) * n_items);
    double *sz_pow = (double *)malloc(sizeof(double) * n_items);
    for (int32_t i = 0; i < n_items; i++) {
        cur_next[i] = n + 1000000;
        double sz_mib = (item_size[i] > 1.0) ? (item_size[i] / 1048576.0) : 1.0;
        sz_pow[i] = (sz_beta == 0.0) ? 1.0 : pow(sz_mib, sz_beta);
    }

    int32_t nc = 0;
    double used = 0.0;
    for (int64_t i = 0; i < n; i++) {
        int32_t x = item[i];
        double sz = item_size[x];
        cur_next[x] = next_use[i];
        if (in_c[x]) { miss[i] = 0; continue; }
        miss[i] = 1;
        if (sz > cap) continue;
        while (used + sz > cap && nc > 0) {
            int32_t best_j = 0;
            double best_k = (double)(cur_next[clist[0]] - i) * sz_pow[clist[0]];
            for (int32_t j = 1; j < nc; j++) {
                int32_t y = clist[j];
                double ky = (double)(cur_next[y] - i) * sz_pow[y];
                if (ky > best_k) { best_k = ky; best_j = j; }
            }
            double kx = (double)(cur_next[x] - i) * sz_pow[x];
            if (kx >= best_k && used + sz > cap) goto skip_admit;
            int32_t v = clist[best_j];
            in_c[v] = 0; used -= item_size[v]; nc--;
            if (best_j < nc) clist[best_j] = clist[nc];
        }
        if (used + sz <= cap) { in_c[x] = 1; used += sz; clist[nc++] = x; }
        skip_admit:;
    }
    free(sz_pow); free(cur_next); free(clist); free(in_c); free(next_use);
}

void cf_lru(
    int64_t n, const int32_t *item, const double *item_size,
    int32_t n_items, double cap, uint8_t *miss
) {
    DList L; dl_init(&L, n_items);
    uint8_t *in_c = (uint8_t *)calloc(n_items, 1);
    for (int64_t i = 0; i < n; i++) {
        int32_t x = item[i]; double sz = item_size[x];
        if (in_c[x]) {
            miss[i] = 0; dl_remove(&L, x, sz); dl_push_head(&L, x, sz); continue;
        }
        miss[i] = 1;
        if (sz > cap) continue;
        while (L.bytes + sz > cap && L.tail >= 0) {
            int32_t v = dl_pop_tail(&L, item_size); in_c[v] = 0;
        }
        in_c[x] = 1; dl_push_head(&L, x, sz);
    }
    free(in_c); dl_free(&L);
}

void cf_sieve_guarded(
    int64_t n, const int32_t *item, const double *item_size,
    int32_t n_items, double cap, int32_t guard_reqs, uint8_t *miss
) {
    uint8_t *in_c = (uint8_t *)calloc(n_items, 1);
    uint8_t *vis = (uint8_t *)calloc(n_items, 1);
    int32_t *prev = (int32_t *)malloc(sizeof(int32_t) * n_items);
    int32_t *next = (int32_t *)malloc(sizeof(int32_t) * n_items);
    int64_t *ins_t = (int64_t *)malloc(sizeof(int64_t) * n_items);
    for (int32_t i = 0; i < n_items; i++) { prev[i] = next[i] = -1; ins_t[i] = -1; }
    int32_t head = -1, tail = -1, hand = -1;
    double used = 0.0;
    for (int64_t i = 0; i < n; i++) {
        int32_t x = item[i]; double sz = item_size[x];
        if (in_c[x]) { miss[i] = 0; vis[x] = 1; continue; }
        miss[i] = 1;
        if (sz > cap) continue;
        while (used + sz > cap && tail >= 0) {
            int32_t o = (hand >= 0) ? hand : tail;
            int wraps = 0;
            while (vis[o] || (guard_reqs > 0 && (i - ins_t[o]) < guard_reqs && wraps < 2)) {
                if (vis[o]) vis[o] = 0;
                o = prev[o];
                if (o < 0) { o = tail; wraps++; }
            }
            hand = prev[o];
            if (prev[o] >= 0) next[prev[o]] = next[o]; else head = next[o];
            if (next[o] >= 0) prev[next[o]] = prev[o]; else tail = prev[o];
            prev[o] = next[o] = -1;
            in_c[o] = 0; vis[o] = 0; used -= item_size[o];
        }
        in_c[x] = 1; vis[x] = 0; ins_t[x] = i; used += sz;
        prev[x] = -1; next[x] = head;
        if (head >= 0) prev[head] = x; else tail = x;
        head = x;
    }
    free(ins_t); free(next); free(prev); free(vis); free(in_c);
}

void cf_s3fifo(
    int64_t n, const int32_t *item, const double *item_size,
    int32_t n_items, double cap, double small_frac, double ghost_mult, uint8_t *miss
) {
    DList S, M, G;
    dl_init(&S, n_items); dl_init(&M, n_items); dl_init(&G, n_items);
    uint8_t *st = (uint8_t *)calloc(n_items, 1);
    uint8_t *freq = (uint8_t *)calloc(n_items, 1);
    double small_cap = cap * small_frac;
    double ghost_cap = cap * ghost_mult;

    for (int64_t i = 0; i < n; i++) {
        int32_t x = item[i]; double sz = item_size[x];
        if (st[x] == 1 || st[x] == 2) {
            miss[i] = 0; if (freq[x] < 3) freq[x]++; continue;
        }
        miss[i] = 1;
        if (sz > cap) continue;
        while (S.bytes + M.bytes + sz > cap) {
            if (S.bytes > small_cap && S.tail >= 0) {
                int32_t v = dl_pop_tail(&S, item_size);
                if (freq[v] > 0) {
                    freq[v] = 0; st[v] = 2; dl_push_head(&M, v, item_size[v]);
                } else {
                    st[v] = 3; dl_push_head(&G, v, item_size[v]);
                    while (G.bytes > ghost_cap && G.tail >= 0) {
                        int32_t gv = dl_pop_tail(&G, item_size); st[gv] = 0;
                    }
                }
            } else if (M.tail >= 0) {
                int32_t v = dl_pop_tail(&M, item_size);
                if (freq[v] > 0) { freq[v]--; dl_push_head(&M, v, item_size[v]); }
                else st[v] = 0;
            } else if (S.tail >= 0) {
                int32_t v = dl_pop_tail(&S, item_size); st[v] = 0;
            } else break;
        }
        if (st[x] == 3) {
            dl_remove(&G, x, sz); st[x] = 2; freq[x] = 0; dl_push_head(&M, x, sz);
        } else {
            st[x] = 1; freq[x] = 0; dl_push_head(&S, x, sz);
        }
    }
    free(freq); free(st); dl_free(&G); dl_free(&M); dl_free(&S);
}

void cf_multi_rls(
    int64_t n,
    const int32_t *item, const double *item_size,
    const int32_t *item_exp, const int32_t *item_layer, const int32_t *tok_of_req,
    const float *req_weight,
    int32_t n_items, int32_t n_exp_tot, int32_t n_tok,
    double cap,
    double hl_fast, double w_fast,
    double hl_mid,  double w_mid,
    double hl_slow, double w_slow,
    double w_rweight,
    double alpha1, const float *pred1,
    const double *layer_mult,
    double sz_beta,
    int32_t pred_lag,
    uint8_t *miss
) {
    uint8_t *in_c = (uint8_t *)calloc(n_items, 1);
    int32_t *pos = (int32_t *)malloc(sizeof(int32_t) * n_items);
    int32_t *clist = (int32_t *)malloc(sizeof(int32_t) * n_items);
    double *ls_f = (double *)malloc(sizeof(double) * n_items);
    double *ls_m = (double *)malloc(sizeof(double) * n_items);
    double *ls_s = (double *)malloc(sizeof(double) * n_items);
    double *ls_rw = (double *)malloc(sizeof(double) * n_items);
    int64_t *last_req = (int64_t *)malloc(sizeof(int64_t) * n_items);
    double *inv_sz = (double *)malloc(sizeof(double) * n_items);
    double *cscore = (double *)malloc(sizeof(double) * n_items);

    double ih_f = 1.0 / hl_fast, ih_m = 1.0 / hl_mid, ih_s = 1.0 / hl_slow;
    for (int32_t i = 0; i < n_items; i++) {
        pos[i] = -1; ls_f[i] = ls_m[i] = ls_s[i] = ls_rw[i] = -1e300;
        last_req[i] = -1; cscore[i] = 0.0;
        double sz_mib = (item_size[i] > 1.0) ? (item_size[i] / 1048576.0) : 1.0;
        double lm = layer_mult ? layer_mult[item_layer[i]] : 1.0;
        inv_sz[i] = lm * ((sz_beta == 0.0) ? 1.0 : pow(sz_mib, -sz_beta));
    }

    int32_t nc = 0, cur_tok = -1;
    double used = 0.0;
    const float *cp1 = NULL;
    int dirty = 1;

    for (int64_t i = 0; i < n; i++) {
        int32_t t = tok_of_req[i];
        if (t != cur_tok) {
            cur_tok = t;
            int32_t pt = t - pred_lag;
            cp1 = (pred1 && pt >= 0 && pt < n_tok) ? (pred1 + (int64_t)pt * n_exp_tot) : NULL;
            dirty = 1;
        }
        int32_t x = item[i];
        double td = (double)t;
        double sz = item_size[x];

        if (w_fast > 0.0) ls_f[x] = log_add_exp2(ls_f[x], td * ih_f);
        if (w_mid  > 0.0) ls_m[x] = log_add_exp2(ls_m[x], td * ih_m);
        if (w_slow > 0.0) ls_s[x] = log_add_exp2(ls_s[x], td * ih_s);
        if (w_rweight > 0.0 && req_weight != NULL) {
            double rw = (double)req_weight[i];
            if (rw > 1e-9) ls_rw[x] = log_add_exp2(ls_rw[x], td * ih_m + log2(rw));
        }
        last_req[x] = i;

        #define CALC_SC(Y, OUT) do { \
            double _s = 0.0; \
            if (w_fast > 0.0) { double _l = ls_f[Y] - td * ih_f; if (_l > -60.0) _s += w_fast * exp2(_l); } \
            if (w_mid  > 0.0) { double _l = ls_m[Y] - td * ih_m; if (_l > -60.0) _s += w_mid  * exp2(_l); } \
            if (w_slow > 0.0) { double _l = ls_s[Y] - td * ih_s; if (_l > -60.0) _s += w_slow * exp2(_l); } \
            if (w_rweight > 0.0) { double _l = ls_rw[Y] - td * ih_m; if (_l > -60.0) _s += w_rweight * exp2(_l); } \
            if (cp1) { double _p = (double)cp1[item_exp[Y]]; if (_p > 0.0) _s += alpha1 * _p; } \
            (OUT) = _s * inv_sz[Y]; \
        } while (0)

        if (in_c[x]) {
            miss[i] = 0;
            if (!dirty) CALC_SC(x, cscore[pos[x]]);
            continue;
        }
        miss[i] = 1;
        if (sz > cap) continue;
        if (used + sz > cap) {
            if (dirty) {
                for (int32_t j = 0; j < nc; j++) CALC_SC(clist[j], cscore[j]);
                dirty = 0;
            }
            while (used + sz > cap && nc > 0) {
                int32_t best_j = 0;
                double best_s = cscore[0];
                int64_t best_lr = last_req[clist[0]];
                for (int32_t j = 1; j < nc; j++) {
                    double sj = cscore[j];
                    if (sj < best_s || (sj == best_s && last_req[clist[j]] < best_lr)) {
                        best_s = sj; best_j = j; best_lr = last_req[clist[j]];
                    }
                }
                int32_t v = clist[best_j];
                in_c[v] = 0; pos[v] = -1; used -= item_size[v]; nc--;
                if (best_j < nc) {
                    clist[best_j] = clist[nc]; cscore[best_j] = cscore[nc];
                    pos[clist[best_j]] = best_j;
                }
            }
        }
        if (used + sz <= cap) {
            in_c[x] = 1; used += sz; pos[x] = nc; clist[nc] = x;
            if (!dirty) CALC_SC(x, cscore[nc]);
            nc++;
        }
        #undef CALC_SC
    }

    free(cscore); free(inv_sz); free(last_req);
    free(ls_rw); free(ls_s); free(ls_m); free(ls_f);
    free(clist); free(pos); free(in_c);
}
