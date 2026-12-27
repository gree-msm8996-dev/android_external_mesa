/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 *
 * Isolated A5xx hardware packet emitter interface.
 * IMPORTANT: Do NOT include a5xx.xml.h or a6xx.xml.h here.
 */

#ifndef TU5_HW_H
#define TU5_HW_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

struct tu5_cs_writer {
   uint32_t *cur;
   uint32_t *end;
};

#define TU5_MAX_GFX_CONST_DWORDS 256
#define TU5_MAX_CS_CONST_DWORDS  256
#define TU5_MAX_VS_VARS          16
#define TU5_MAX_TEXTURES         16
#define TU5_MAX_SAMPLERS         16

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

/* Matches enum a3xx_color_swap without pulling XML headers. */
enum tu5_color_swap {
   TU5_SWAP_WZYX = 0,
   TU5_SWAP_WXYZ = 1,
   TU5_SWAP_ZYXW = 2,
   TU5_SWAP_XYZW = 3,
};

struct tu5_hw_fmt_caps {
   bool has_vtx;
   bool has_tex;
   bool has_rb;
   bool is_srgb;
   bool is_depth;
   bool is_stencil;
   bool is_compressed;
   bool is_int;
   bool is_sint;
   bool is_uint;
   uint8_t swap; /* enum tu5_color_swap */
};

bool tu5_hw_get_fmt_caps(enum pipe_format pfmt, struct tu5_hw_fmt_caps *out);

enum tu5_depth_fmt {
   TU5_DFMT_NONE            = 0,
   TU5_DFMT_D16_UNORM       = 1,
   TU5_DFMT_D24_UNORM_S8_UINT = 2,
   TU5_DFMT_D32_SFLOAT      = 3,
};

enum tu5_prim_type {
   TU5_PRIM_POINT_LIST     = 0,
   TU5_PRIM_LINE_LIST      = 1,
   TU5_PRIM_LINE_STRIP     = 2,
   TU5_PRIM_TRIANGLE_LIST  = 3,
   TU5_PRIM_TRIANGLE_STRIP = 4,
   TU5_PRIM_TRIANGLE_FAN   = 5,
};

enum tu5_compare_op {
   TU5_CMP_NEVER         = 0,
   TU5_CMP_LESS          = 1,
   TU5_CMP_EQUAL         = 2,
   TU5_CMP_LESS_OR_EQUAL = 3,
   TU5_CMP_GREATER       = 4,
   TU5_CMP_NOT_EQUAL     = 5,
   TU5_CMP_GREATER_OR_EQUAL = 6,
   TU5_CMP_ALWAYS        = 7,
};

enum tu5_blend_factor {
   TU5_BF_ZERO                     = 0,
   TU5_BF_ONE                      = 1,
   TU5_BF_SRC_COLOR                = 2,
   TU5_BF_ONE_MINUS_SRC_COLOR      = 3,
   TU5_BF_DST_COLOR                = 4,
   TU5_BF_ONE_MINUS_DST_COLOR      = 5,
   TU5_BF_SRC_ALPHA                = 6,
   TU5_BF_ONE_MINUS_SRC_ALPHA      = 7,
   TU5_BF_DST_ALPHA                = 8,
   TU5_BF_ONE_MINUS_DST_ALPHA      = 9,
   TU5_BF_CONSTANT_COLOR           = 10,
   TU5_BF_ONE_MINUS_CONSTANT_COLOR = 11,
   TU5_BF_CONSTANT_ALPHA           = 12,
   TU5_BF_ONE_MINUS_CONSTANT_ALPHA = 13,
   TU5_BF_SRC_ALPHA_SATURATE       = 14,
};

enum tu5_blend_op {
   TU5_BO_ADD              = 0,
   TU5_BO_SUBTRACT         = 1,
   TU5_BO_REVERSE_SUBTRACT = 2,
   TU5_BO_MIN              = 3,
   TU5_BO_MAX              = 4,
};

enum tu5_logic_op {
   TU5_ROP_CLEAR         = 0,
   TU5_ROP_NOR           = 1,
   TU5_ROP_AND_INVERTED  = 2,
   TU5_ROP_COPY_INVERTED = 3,
   TU5_ROP_AND_REVERSE   = 4,
   TU5_ROP_INVERT        = 5,
   TU5_ROP_XOR           = 6,
   TU5_ROP_NAND          = 7,
   TU5_ROP_AND           = 8,
   TU5_ROP_EQUIV         = 9,
   TU5_ROP_NOOP          = 10,
   TU5_ROP_OR_INVERTED   = 11,
   TU5_ROP_COPY          = 12,
   TU5_ROP_OR_REVERSE    = 13,
   TU5_ROP_OR            = 14,
   TU5_ROP_SET           = 15,
};

enum tu5_cull_mode {
   TU5_CULL_NONE  = 0,
   TU5_CULL_FRONT = 1,
   TU5_CULL_BACK  = 2,
   TU5_CULL_BOTH  = 3,
};

enum tu5_poly_mode {
   TU5_POLY_FILL  = 0,
   TU5_POLY_LINE  = 1,
   TU5_POLY_POINT = 2,
};

enum tu5_tex_filter {
   TU5_FILTER_NEAREST = 0,
   TU5_FILTER_LINEAR  = 1,
};

enum tu5_tex_wrap {
   TU5_WRAP_REPEAT          = 0,
   TU5_WRAP_CLAMP_TO_EDGE   = 1,
   TU5_WRAP_MIRROR_REPEAT   = 2,
   TU5_WRAP_CLAMP_TO_BORDER = 3,
   TU5_WRAP_MIRROR_CLAMP    = 4,
};

enum tu5_tex_swiz {
   TU5_SWIZ_X    = 0,
   TU5_SWIZ_Y    = 1,
   TU5_SWIZ_Z    = 2,
   TU5_SWIZ_W    = 3,
   TU5_SWIZ_ZERO = 4,
   TU5_SWIZ_ONE  = 5,
};

struct tu5_mrt_desc {
   uint64_t iova;
   uint32_t pitch;
   uint32_t array_pitch;
   enum pipe_format fmt;
   bool valid;
};

struct tu5_zs_desc {
   uint64_t iova;
   uint32_t pitch;
   uint32_t array_pitch;
   enum tu5_depth_fmt fmt;
};

struct tu5_mrt_blend_state {
   bool enable;
   uint8_t write_mask;
   enum tu5_blend_factor src_rgb, dst_rgb, src_alpha, dst_alpha;
   enum tu5_blend_op op_rgb, op_alpha;
};

struct tu5_blend_state {
   struct tu5_mrt_blend_state mrt[8];
   uint32_t attachment_count;
   bool independent_blend;
   bool logic_op_enable;
   enum tu5_logic_op logic_op;
   float constants[4];
};

struct tu5_zsa_state {
   bool depth_test;
   bool depth_write;
   enum tu5_compare_op depth_op;
};

struct tu5_rast_state {
   enum tu5_cull_mode cull_mode;
   bool front_cw;
   enum tu5_poly_mode poly_mode;
   float line_width;
   bool depth_bias_enable;
   float depth_bias_constant;
   float depth_bias_slope;
   float depth_bias_clamp;
};

struct tu5_draw_info {
   enum tu5_prim_type prim;
   uint32_t count;
   uint32_t instance_count;
   int32_t vertex_offset;
   uint32_t first_instance;
   bool indexed;
   bool index_32bit;
   uint64_t index_iova;
   uint32_t max_indices;
};

struct tu5_sampler_desc {
   enum tu5_tex_filter min_filter, mag_filter;
   bool mip_linear;
   enum tu5_tex_wrap wrap_s, wrap_t, wrap_r;
   float lod_bias, min_lod, max_lod;
   bool unnormalized_coords;
   bool compare_enable;
   enum tu5_compare_op compare_op;
   bool aniso_enable;
   float max_anisotropy;
};

struct tu5_tex_desc {
   uint64_t iova;
   uint32_t width, height, depth;
   uint32_t pitch, array_pitch;
   uint32_t pitchalign; /* log2(pitch_align_bytes) - 6 */
   enum pipe_format fmt;
   enum tu5_tex_swiz swiz[4];
   uint32_t miplevels;
   bool valid;
};

struct tu5_stage_resources {
   const struct tu5_tex_desc *texs;
   uint32_t tex_cnt;
   const struct tu5_sampler_desc *samps;
   uint32_t samp_cnt;
   const struct tu5_ssbo_desc *ssbos;
   uint32_t ssbo_cnt;
   const uint32_t *consts;
   uint32_t const_dwords;
};

struct tu5_vtx_attr_desc {
   uint32_t binding;
   uint32_t offset;
   enum pipe_format fmt;
   uint32_t regid;
   uint32_t compmask;
   bool is_int;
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
   bool vs_has_ssbo;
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
   bool fs_has_ssbo;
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

   /* Varying interpolation / point sprite replacement */
   uint32_t vinterp[8];
   uint32_t vpsrepl[8];

   /* Pipeline fixed-function state */
   struct tu5_rast_state rast;
   struct tu5_zsa_state zsa;
   struct tu5_blend_state blend;
};

/* Reserve estimates (in dwords) for callers using tu_cs_reserve_space(). */
#define TU5_HW_INIT_DWORDS         96
#define TU5_HW_BARRIER_DWORDS      24
#define TU5_HW_SYSMEM_BEGIN_DWORDS 256
#define TU5_HW_SYSMEM_CLEAR_DWORDS 128
#define TU5_HW_SYSMEM_END_DWORDS   32
#define TU5_HW_BLIT2D_SETUP_DWORDS 24
#define TU5_HW_BLIT2D_OP_DWORDS    48
#define TU5_HW_BLIT2D_FINI_DWORDS  40

static inline uint32_t
tu5_hw_stage_res_dwords(const struct tu5_stage_resources *r)
{
   if (!r)
      return 0;
   uint32_t padded_consts = r->const_dwords ? ((r->const_dwords + 15u) & ~15u) : 0;
   uint32_t d = 0;
   if (padded_consts)
      d += 4 + padded_consts;
   if (r->ssbo_cnt)
      d += 8 + 4 * r->ssbo_cnt;
   if (r->samp_cnt)
      d += 4 + 4 * r->samp_cnt;
   if (r->tex_cnt)
      d += 4 + 12 * r->tex_cnt;
   return d;
}

static inline uint32_t
tu5_hw_dispatch_dwords(const struct tu5_stage_resources *cs_res)
{
   return 140 + tu5_hw_stage_res_dwords(cs_res);
}

static inline uint32_t
tu5_hw_gfx_draw_dwords(uint32_t vtx_attr_cnt,
                       const struct tu5_stage_resources *vs_res,
                       const struct tu5_stage_resources *fs_res)
{
   return 440 + 12 * vtx_attr_cnt +
          tu5_hw_stage_res_dwords(vs_res) +
          tu5_hw_stage_res_dwords(fs_res);
}

void tu5_hw_emit_init(struct tu5_cs_writer *w);
void tu5_hw_emit_barrier(struct tu5_cs_writer *w, uint64_t ts_iova);
void tu5_hw_emit_dispatch(struct tu5_cs_writer *w,
                          const struct tu5_cs_prog_info *prog,
                          const struct tu5_stage_resources *cs_res,
                          const uint32_t groups[3],
                          uint64_t ts_iova);

void tu5_hw_emit_sysmem_begin(struct tu5_cs_writer *w,
                              uint32_t fb_w,
                              uint32_t fb_h,
                              const struct tu5_mrt_desc *mrts,
                              uint32_t mrt_cnt,
                              const struct tu5_zs_desc *zs);
void tu5_hw_emit_sysmem_clear(struct tu5_cs_writer *w,
                              uint32_t clear_color_mask,
                              const uint32_t packed_colors[8][4],
                              bool clear_depth,
                              bool clear_stencil,
                              uint32_t packed_zs,
                              uint64_t ts_iova);
void tu5_hw_emit_gfx_draw(struct tu5_cs_writer *w,
                          const struct tu5_gfx_prog_info *prog,
                          const struct tu5_viewport_scissor *vp,
                          const struct tu5_vtx_buf_desc *vtx_bufs,
                          uint32_t vtx_buf_cnt,
                          const struct tu5_vtx_attr_desc *vtx_attrs,
                          uint32_t vtx_attr_cnt,
                          const struct tu5_stage_resources *vs_res,
                          const struct tu5_stage_resources *fs_res,
                          const struct tu5_draw_info *draw);
void tu5_hw_emit_sysmem_end(struct tu5_cs_writer *w, uint64_t ts_iova);

void tu5_hw_emit_blit2d_setup(struct tu5_cs_writer *w);
void tu5_hw_emit_blit2d_buf_chunk(struct tu5_cs_writer *w,
                                  uint64_t src_iova,
                                  uint64_t dst_iova,
                                  uint32_t size_bytes);
void tu5_hw_emit_blit2d_img(struct tu5_cs_writer *w,
                            uint64_t src_iova,
                            uint32_t src_pitch,
                            uint32_t src_array_pitch,
                            enum pipe_format src_fmt,
                            uint32_t sx, uint32_t sy,
                            uint64_t dst_iova,
                            uint32_t dst_pitch,
                            uint32_t dst_array_pitch,
                            enum pipe_format dst_fmt,
                            uint32_t dx, uint32_t dy,
                            uint32_t width, uint32_t height);
void tu5_hw_emit_blit2d_fini(struct tu5_cs_writer *w, uint64_t ts_iova);

void tu5_hw_emit_mem_write(struct tu5_cs_writer *w,
                           uint64_t dst_iova,
                           const uint32_t *dwords,
                           uint32_t count);

#ifdef __cplusplus
}
#endif

#endif /* TU5_HW_H */
