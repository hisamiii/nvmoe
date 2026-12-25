/* C++ test binary for NC16 v6 loader: parse + validate a .nc16 v6 file. */

#include <cstdio>
#include <cstring>
#include "runtime/nc16_v6_loader.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file.nc16>\n", argv[0]);
        return 2;
    }

    nc16::Nc16V6Loader loader;
    int rc = loader.open(argv[1]);
    if (rc != 0) {
        fprintf(stderr, "open failed: rc=%d\n", rc);
        return 1;
    }

    const Nc16GlobalHeader& hdr = loader.header();
    const Nc16V6Extension& ext = loader.v6_ext();

    printf("version=%u flags=%#010x tables=%u dense=%u experts=%u\n",
           hdr.version, hdr.flags, hdr.tans_tables_count,
           hdr.dense_toc_count, hdr.expert_toc_count);
    printf("file_bytes=%llu dense_data=%llu expert_data=%llu\n",
           (unsigned long long)hdr.total_file_bytes,
           (unsigned long long)hdr.dense_data_bytes,
           (unsigned long long)hdr.expert_data_bytes);
    printf("v6_ext: w2_chunk=%u w1_align=%u order_count=%u hdr_crc32c=%#010x\n",
           ext.w2_chunk_bytes, ext.w1_split_align, ext.order_table_count,
           ext.header_crc32c);

    /* verify header CRC32C */
    if (!loader.verify_header_crc32c()) {
        fprintf(stderr, "header CRC32C mismatch!\n");
        return 1;
    }
    printf("header_crc32c: OK\n");

    /* validate all section offsets are 4 KiB-aligned */
    struct { const char* name; uint64_t off; } sections[] = {
        {"tables", hdr.tans_tables_offset},
        {"dense_toc", hdr.dense_toc_offset},
        {"dense_data", hdr.dense_data_offset},
        {"expert_toc", hdr.expert_toc_offset},
        {"expert_data", hdr.expert_data_offset},
    };
    for (auto& s : sections) {
        if (s.off == 0) continue;
        if (s.off % 4096 != 0) {
            fprintf(stderr, "section %s offset %llu not 4K-aligned!\n",
                    s.name, (unsigned long long)s.off);
            return 1;
        }
    }
    printf("section alignment: OK\n");

    /* validate tables */
    for (const auto& t : loader.tables()) {
        if (t.file_offset % 4096 != 0) {
            fprintf(stderr, "table %u offset not 4K-aligned!\n", t.table_id);
            return 1;
        }
        printf("  table %u codec=%u meta=%u lut=%u off=%llu\n",
               t.table_id, t.codec, t.meta_bytes, t.lut_bytes,
               (unsigned long long)t.file_offset);
    }

    /* validate dense tensors */
    for (const auto& td : loader.dense_tensors()) {
        char name[65];
        memcpy(name, td.name, 64);
        name[64] = '\0';
        if (td.file_offset % 64 != 0) {
            fprintf(stderr, "tensor %s offset not 64B-aligned!\n", name);
            return 1;
        }
        printf("  dense %s codec=%u off=%llu raw=%llu s0=%u s1=%u s2=%u\n",
               name, td.codec, (unsigned long long)td.file_offset,
               (unsigned long long)td.raw_bytes,
               td.stream0_bytes, td.stream1_bytes, td.stream2_bytes);
    }

    /* external lm_head (Penumbra sidecar) validation */
    if (loader.lmhead_external()) {
        const Nc16TensorDescriptor* lh = loader.lmhead_desc();
        if (!lh) {
            fprintf(stderr, "lmhead external flag set but no descriptor!\n");
            return 1;
        }
        if (lh->codec != NC16_CODEC_PENUMBRA_LMHEAD ||
            !(lh->flags & NC16_TD_FLAG_V6_LMHEAD_EXTERNAL) ||
            lh->file_offset != 0 || lh->stream0_bytes != 0 ||
            lh->stream1_bytes != 0 || lh->stream2_bytes != 0) {
            fprintf(stderr, "lmhead external descriptor malformed!\n");
            return 1;
        }
        printf("lmhead: EXTERNAL sidecar=%s raw=%llu crc32=%#010x (served by .penumbra)\n",
               loader.lmhead_sidecar(), (unsigned long long)lh->raw_bytes, lh->crc32);
    } else {
        printf("lmhead: in-file\n");
    }

    /* validate experts */
    for (const auto& e : loader.experts()) {
        if (e.desc.file_offset % 4096 != 0) {
            fprintf(stderr, "expert L%uE%u offset not 4K-aligned!\n",
                    e.desc.layer_idx, e.desc.expert_idx);
            return 1;
        }
        bool split = (e.slab_flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) != 0;
        printf("  expert L%uE%u na=%u flags=%#06x split=%d w1_off=%llu w1_bytes=%u w2_off=%llu w2_bytes=%u\n",
               e.desc.layer_idx, e.desc.expert_idx, e.n_alive, e.slab_flags,
               split ? 1 : 0,
               (unsigned long long)e.w1_extent_off, e.w1_extent_bytes,
               (unsigned long long)e.w2_extent_off, e.w2_extent_bytes);
        if (split) {
            if (e.w1_extent_off % 4096 != 0 || e.w2_extent_off % 4096 != 0) {
                fprintf(stderr, "split extents not 4K-aligned!\n");
                return 1;
            }
        }
        if (e.slab_flags & NC16_SLAB_FLAG_V6_W2_PAGED4K) {
            if (!e.has_w2v6) {
                fprintf(stderr, "expert L%uE%u: W2_PAGED4K flag but no W2V6 header!\n",
                        e.desc.layer_idx, e.desc.expert_idx);
                return 1;
            }
            if (e.w2_stream_off % 4096 != 0) {
                fprintf(stderr, "expert L%uE%u: w2 stream not 4K-aligned!\n",
                        e.desc.layer_idx, e.desc.expert_idx);
                return 1;
            }
            if (e.w2_pg_col_len != (uint32_t)e.w2_n_4k_pages * 2u) {
                fprintf(stderr, "expert L%uE%u: page table length mismatch!\n",
                        e.desc.layer_idx, e.desc.expert_idx);
                return 1;
            }
            if (e.w2_stream_off + e.w2_stream_len > e.w2_extent_bytes) {
                fprintf(stderr, "expert L%uE%u: w2 stream overruns extent!\n",
                        e.desc.layer_idx, e.desc.expert_idx);
                return 1;
            }
            printf("    w2v6: pages=%u scales=%uB(%s) col_dir=%uB pg=%uB stream=off+%u/%uB perm=%u\n",
                   e.w2_n_4k_pages, e.w2_scales_len,
                   e.w2_scales_codec == 1 ? "tans" : "raw",
                   e.w2_col_dir_len, e.w2_pg_col_len,
                   e.w2_stream_off, e.w2_stream_len, e.w2_perm_mode);
        }
        if (e.slab_flags & NC16_SLAB_FLAG_V6_SCALES_TANS) {
            if (e.tbl_w1_scale == 0xFFFFu || e.tbl_w2_scale == 0xFFFFu) {
                fprintf(stderr, "expert L%uE%u: SCALES_TANS but no scale tables!\n",
                        e.desc.layer_idx, e.desc.expert_idx);
                return 1;
            }
        }
    }

    printf("ALL CHECKS PASSED\n");
    loader.close();
    return 0;
}
