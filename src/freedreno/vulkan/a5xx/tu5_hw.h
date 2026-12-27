/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 */

#ifndef TU5_HW_H
#define TU5_HW_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct tu5_cs_writer {
   uint32_t *cur;
   uint32_t *end;
};

struct tu5_ssbo_desc {
   uint64_t iova;
   uint32_t size;
};

struct tu5_cs_prog_info {
   uint64_t shader_iova;
   uint32_t instrlen;
   uint32_t constlen;
   uint32_t max_reg;
   uint32_t max_half_reg;
   uint32_t branchstack_hw;
   bool double_threadsize;
   bool has_ssbo;
   uint32_t local_id_regid;
   uint32_t wg_id_regid;
   uint32_t local_size[3];
   uint32_t pvtmem_size;
};

enum tu5_color_fmt {
   TU5_FMT_R8G8B8A8_UNORM = 0,
   TU5_FMT_B8G8R8A8_UNORM = 1,
   TU5_FMT_R8G8B8A8_SRGB  = 2,
};

enum tu5_vtx_fmt {
   TU5_VFMT_R32G32_FLOAT       = 0,
   TU5_VFMT_R32G32B32_FLOAT    = 1,
   TU5_VFMT_R32G32B32A32_FLOAT = 2,
};

struct tu5_mrt_desc {
   uint64_t iova;
   uint32_t pitch;
   uint32_t array_pitch;
   enum tu5_color_fmt fmt;
};

struct tu5_vtx_attr_desc {
   uint32_t binding;
   uint32_t offset;
   enum tu5_vtx_fmt fmt;
   uint32_t regid;
   uint32_t compmask;
};

struct tu5_vtx_buf_desc {
   uint64_t iova;
   uint32_t size;
   uint32_t stride;
};

struct tu5_vs_out_var {
   uint32_t regid;
   uint32_t compmask;
   uint32_t loc;
};

struct tu5_viewport_scissor {
   float x, y, width, height;
   float min_depth, max_depth;
   int32_t sc_x, sc_y;
   uint32_t sc_w, sc_h;
};

#define TU5_MAX_GFX_CONST_DWORDS 64
#define TU5_MAX_VS_VARS          16

struct tu5_gfx_prog_info {
   /* Vertex shader */
   uint64_t vs_iova;
   uint32_t vs_instrlen;
   uint32_t vs_constlen; /* in vec4 */
   uint32_t vs_max_reg;
   uint32_t vs_max_half_reg;
   uint32_t vs_branchstack_hw;
   bool vs_double_threadsize;
   bool vs_writes_psize;
   uint32_t vtx_id_regid;
   uint32_t inst_id_regid;
   uint32_t vs_out_cnt;
   uint32_t vs_max_loc;
   struct tu5_vs_out_var vs_vars[TU5_MAX_VS_VARS];
   uint32_t varmask[4];

   /* Fragment shader */
   uint64_t fs_iova;
   uint32_t fs_instrlen;
   uint32_t fs_constlen; /* in vec4 */
   uint32_t fs_max_reg;
   uint32_t fs_max_half_reg;
   uint32_t fs_branchstack_hw;
   bool fs_double_threadsize;
   uint32_t fs_total_in;
   uint32_t color_regid[8];
   bool color_half[8];
   uint32_t num_rts;
   uint32_t ij_regid[6];
   uint32_t coord_regid;
   uint32_t zwcoord_regid;
   uint32_t fragcoord_compmask;
   uint32_t face_regid;
   uint32_t samp_id_regid;
   uint32_t samp_mask_regid;
   bool fs_frag_face;
   bool fs_need_pixlod;
   bool vs_need_pixlod;
   uint32_t psize_loc;

   /* Immediate/driver constant pools */
   uint32_t vs_consts[TU5_MAX_GFX_CONST_DWORDS];
   uint32_t vs_const_dwords;
   uint32_t fs_consts[TU5_MAX_GFX_CONST_DWORDS];
   uint32_t fs_const_dwords;
};

/* Reserve estimates (in dwords) for callers using tu_cs_reserve_space(). */
#define TU5_HW_INIT_DWORDS         96
#define TU5_HW_BARRIER_DWORDS      24
#define TU5_HW_SYSMEM_BEGIN_DWORDS 160
#define TU5_HW_SYSMEM_END_DWORDS   32

static inline uint32_t
tu5_hw_dispatch_dwords(uint32_t ssbo_count, uint32_t const_dwords)
{
   return 128 + 4 * ssbo_count + const_dwords;
}

static inline uint32_t
tu5_hw_gfx_draw_dwords(uint32_t vtx_attr_cnt,
                       uint32_t vs_const_dwords,
                       uint32_t fs_const_dwords)
{
   return 280 + 12 * vtx_attr_cnt + vs_const_dwords + fs_const_dwords;
}

void tu5_hw_emit_init(struct tu5_cs_writer *w);
void tu5_hw_emit_barrier(struct tu5_cs_writer *w, uint64_t ts_iova);
void tu5_hw_emit_dispatch(struct tu5_cs_writer *w,
                          const struct tu5_cs_prog_info *prog,
                          const struct tu5_ssbo_desc *ssbos,
                          uint32_t ssbo_count,
                          const uint32_t *consts,
                          uint32_t const_dwords,
                          const uint32_t groups[3],
                          uint64_t ts_iova);

void tu5_hw_emit_sysmem_begin(struct tu5_cs_writer *w,
                              uint32_t fb_w,
                              uint32_t fb_h,
                              const struct tu5_mrt_desc *mrt0);
void tu5_hw_emit_gfx_draw(struct tu5_cs_writer *w,
                          const struct tu5_gfx_prog_info *prog,
                          const struct tu5_viewport_scissor *vp,
                          const struct tu5_vtx_buf_desc *vtx_bufs,
                          uint32_t vtx_buf_cnt,
                          const struct tu5_vtx_attr_desc *vtx_attrs,
                          uint32_t vtx_attr_cnt,
                          uint32_t vertex_count,
                          uint32_t instance_count,
                          uint32_t first_vertex,
                          uint32_t first_instance);
void tu5_hw_emit_sysmem_end(struct tu5_cs_writer *w, uint64_t ts_iova);

#ifdef __cplusplus
}
#endif

#endif /* TU5_HW_H */
