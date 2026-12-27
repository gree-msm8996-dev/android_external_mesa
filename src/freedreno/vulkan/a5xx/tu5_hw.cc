/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 *
 * Isolated A5xx hardware packet emitter.
 * IMPORTANT: Must NOT include tu_common.h or a6xx.xml.h (359 enum collisions
 * exist between a5xx.xml and a6xx.xml).
 */

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "tu5_hw.h"

#include "util/half_float.h"
#include "util/u_math.h"
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"
#include "a5xx.xml.h"
#include "common/freedreno_pm4.h"

#define TU5_REG_INVALID ((63u << 2) | 0u)

static inline uint32_t
tu5_regid(unsigned num, unsigned comp)
{
   return (num << 2) | (comp & 0x3);
}

static inline bool
tu5_valid_reg(uint32_t r)
{
   return r != TU5_REG_INVALID;
}

static inline void
w_emit(struct tu5_cs_writer *w, uint32_t val)
{
   assert(w->cur < w->end);
   *w->cur++ = val;
}

static inline void
w_emit_qw(struct tu5_cs_writer *w, uint64_t val)
{
   w_emit(w, (uint32_t) (val & 0xffffffffu));
   w_emit(w, (uint32_t) (val >> 32));
}

static inline void
w_pkt4(struct tu5_cs_writer *w, uint16_t reg, uint16_t cnt)
{
   w_emit(w, pm4_pkt4_hdr(reg, cnt));
}

static inline void
w_pkt7(struct tu5_cs_writer *w, uint8_t opcode, uint16_t cnt)
{
   w_emit(w, pm4_pkt7_hdr(opcode, cnt));
}

static inline void
w_wfi(struct tu5_cs_writer *w)
{
   w_pkt7(w, CP_WAIT_FOR_IDLE, 0);
}

static inline void
w_uche_invalidate(struct tu5_cs_writer *w)
{
   w_pkt4(w, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   w_emit(w, 0x00000000); /* UCHE_CACHE_INVALIDATE_MIN_LO */
   w_emit(w, 0x00000000); /* UCHE_CACHE_INVALIDATE_MIN_HI */
   w_emit(w, 0x00000000); /* UCHE_CACHE_INVALIDATE_MAX_LO */
   w_emit(w, 0x00000000); /* UCHE_CACHE_INVALIDATE_MAX_HI */
   w_emit(w, 0x00000012); /* UCHE_CACHE_INVALIDATE */
}

static inline void
w_event_write(struct tu5_cs_writer *w, enum vgt_event_type evt, uint64_t ts_iova)
{
   if (ts_iova) {
      w_pkt7(w, CP_EVENT_WRITE, 4);
      w_emit(w, CP_EVENT_WRITE_0_EVENT(evt));
      w_emit_qw(w, ts_iova);
      w_emit(w, 0x00000000);
   } else {
      w_pkt7(w, CP_EVENT_WRITE, 1);
      w_emit(w, CP_EVENT_WRITE_0_EVENT(evt));
   }
}

static inline void
w_cache_flush_ts(struct tu5_cs_writer *w, uint64_t ts_iova)
{
   assert(ts_iova != 0);
   w_event_write(w, CACHE_FLUSH_TS, ts_iova);
}

static inline void
w_load_shader(struct tu5_cs_writer *w,
              enum a4xx_state_block sb,
              uint64_t iova,
              uint32_t instrlen)
{
   if (!instrlen)
      return;
   w_pkt7(w, CP_LOAD_STATE4, 3);
   w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                CP_LOAD_STATE4_0_NUM_UNIT(instrlen));
   w_emit(w, CP_LOAD_STATE4_1_EXT_SRC_ADDR((uint32_t) iova) |
                CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER));
   w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(iova >> 32));
}

static inline void
w_load_consts(struct tu5_cs_writer *w,
              enum a4xx_state_block sb,
              const uint32_t *consts,
              uint32_t const_dwords)
{
   if (!const_dwords)
      return;
   /* Pad to 4-vec4 (16-dword) const_upload_unit boundary. */
   uint32_t padded_dwords = (const_dwords + 15u) & ~15u;
   uint32_t num_units = padded_dwords / 4u;
   w_pkt7(w, CP_LOAD_STATE4, 3 + padded_dwords);
   w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                CP_LOAD_STATE4_0_NUM_UNIT(num_units));
   w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < padded_dwords; i++)
      w_emit(w, i < const_dwords ? consts[i] : 0u);
}

void
tu5_hw_emit_init(struct tu5_cs_writer *w)
{
   w_pkt7(w, CP_SET_RENDER_MODE, 5);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   w_emit(w, 0x00000000); /* ADDR_LO */
   w_emit(w, 0x00000000); /* ADDR_HI */
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);

   w_uche_invalidate(w);
   w_wfi(w);

   w_pkt4(w, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   w_emit(w, 0x000fffff);

   /* Cold-context A530 init registers matching fd5_emit_restore(). */
   w_pkt4(w, REG_A5XX_RB_MODE_CNTL, 1);
   w_emit(w, 0x00000044);

   w_pkt4(w, REG_A5XX_RB_DBG_ECO_CNTL, 1);
   w_emit(w, 0x00100000);

   w_pkt4(w, REG_A5XX_PC_MODE_CNTL, 1);
   w_emit(w, 0x0000001f);

   w_pkt4(w, REG_A5XX_SP_MODE_CNTL, 1);
   w_emit(w, 0x0000001e);

   w_pkt4(w, REG_A5XX_SP_DBG_ECO_CNTL, 1);
   w_emit(w, 0x40000800);

   w_pkt4(w, REG_A5XX_TPL1_MODE_CNTL, 1);
   w_emit(w, 0x00000544);

   w_pkt4(w, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   w_emit(w, 0x00000080);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_VPC_DBG_ECO_CNTL, 1);
   w_emit(w, 0x00000400);

   w_pkt4(w, REG_A5XX_HLSQ_MODE_CNTL, 1);
   w_emit(w, 0x00000001);

   w_pkt4(w, REG_A5XX_VPC_MODE_CNTL, 1);
   w_emit(w, 0x00000000);

   w_pkt7(w, CP_SET_DRAW_STATE, 3);
   w_emit(w, CP_SET_DRAW_STATE__0_COUNT(0) |
                CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                CP_SET_DRAW_STATE__0_GROUP_ID(0));
   w_emit(w, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   w_emit(w, CP_SET_DRAW_STATE__2_ADDR_HI(0));
}

void
tu5_hw_emit_barrier(struct tu5_cs_writer *w, uint64_t ts_iova)
{
   w_cache_flush_ts(w, ts_iova);
   w_uche_invalidate(w);
   w_wfi(w);
}

void
tu5_hw_emit_dispatch(struct tu5_cs_writer *w,
                     const struct tu5_cs_prog_info *prog,
                     const struct tu5_ssbo_desc *ssbos,
                     uint32_t ssbo_count,
                     const uint32_t *consts,
                     uint32_t const_dwords,
                     const uint32_t groups[3],
                     uint64_t ts_iova)
{
   enum a3xx_threadsize thrsz = prog->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   uint32_t instrlen = prog->instrlen;
   if (instrlen > 32)
      instrlen = 0;

   assert(prog->constlen % 4 == 0);
   uint32_t constlen = prog->constlen / 4;

   /* Match fd5_compute.c cs_program_emit() and stage193 compute.txt */
   w_pkt4(w, REG_A5XX_SP_SP_CNTL, 1);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_HLSQ_CONTROL_0_REG, 1);
   w_emit(w, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(TWO_QUADS) |
                A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(thrsz) |
                0x00000880);

   w_pkt4(w, REG_A5XX_SP_CS_CTRL_REG0, 1);
   w_emit(w, A5XX_SP_CS_CTRL_REG0_THREADSIZE(thrsz) |
                A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(prog->max_half_reg + 1) |
                A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(prog->max_reg + 1) |
                A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(prog->branchstack_hw) |
                (instrlen != 0 ? A5XX_SP_CS_CTRL_REG0_BUFFER : 0) |
                0x2);

   w_pkt4(w, REG_A5XX_HLSQ_CS_CONFIG, 1);
   w_emit(w, A5XX_HLSQ_CS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_CS_CONFIG_SHADEROBJOFFSET(0) |
                A5XX_HLSQ_CS_CONFIG_ENABLED);

   w_pkt4(w, REG_A5XX_HLSQ_CS_CNTL, 1);
   w_emit(w, A5XX_HLSQ_CS_CNTL_INSTRLEN(instrlen) |
                (prog->has_ssbo ? A5XX_HLSQ_CS_CNTL_SSBO_ENABLE : 0));

   w_pkt4(w, REG_A5XX_SP_CS_CONFIG, 1);
   w_emit(w, A5XX_SP_CS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_CS_CONFIG_SHADEROBJOFFSET(0) |
                A5XX_SP_CS_CONFIG_ENABLED);

   w_pkt4(w, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   w_emit(w, constlen);
   w_emit(w, instrlen);

   /* SP_CS_OBJ_START_LO/HI + SP_CS_PVT_MEM_PARAM/ADDR_LO/ADDR_HI/SIZE */
   w_pkt4(w, REG_A5XX_SP_CS_OBJ_START_LO, 6);
   w_emit_qw(w, prog->shader_iova);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   w_emit(w, 0x01f00000);

   w_pkt4(w, REG_A5XX_HLSQ_CS_CNTL_0, 2);
   w_emit(w, A5XX_HLSQ_CS_CNTL_0_WGIDCONSTID(prog->wg_id_regid) |
                A5XX_HLSQ_CS_CNTL_0_UNK0(tu5_regid(63, 0)) |
                A5XX_HLSQ_CS_CNTL_0_UNK1(tu5_regid(63, 0)) |
                A5XX_HLSQ_CS_CNTL_0_LOCALIDREGID(prog->local_id_regid));
   w_emit(w, 0x00000001); /* HLSQ_CS_CNTL_1 */

   w_load_shader(w, SB4_CS_SHADER, prog->shader_iova, instrlen);

   w_pkt4(w, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   w_emit(w, 0x00000000);

   if (ssbo_count > 0) {
      /* Unlike a6xx, A5xx SSBO size is in bytes. */
      w_pkt7(w, CP_LOAD_STATE4, 3 + 2 * ssbo_count);
      w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                   CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                   CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                   CP_LOAD_STATE4_0_NUM_UNIT(ssbo_count));
      w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                   CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < ssbo_count; i++) {
         uint32_t sz = ssbos[i].size;
         w_emit(w, A5XX_SSBO_1_0_WIDTH(sz & 0xffffu));
         w_emit(w, A5XX_SSBO_1_1_HEIGHT(sz >> 16));
      }

      w_pkt7(w, CP_LOAD_STATE4, 3 + 2 * ssbo_count);
      w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                   CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                   CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                   CP_LOAD_STATE4_0_NUM_UNIT(ssbo_count));
      w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_UBO) |
                   CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < ssbo_count; i++)
         w_emit_qw(w, ssbos[i].iova);
   }

   w_wfi(w);
   w_load_consts(w, SB4_CS_SHADER, consts, const_dwords);

   const uint32_t *ls = prog->local_size;
   w_pkt4(w, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   w_emit(w, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(ls[0] - 1) |
                A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(ls[1] - 1) |
                A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(ls[2] - 1));
   w_emit(w, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(ls[0] * groups[0]));
   w_emit(w, 0x00000000);
   w_emit(w, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(ls[1] * groups[1]));
   w_emit(w, 0x00000000);
   w_emit(w, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(ls[2] * groups[2]));
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   w_emit(w, 0x00000001);
   w_emit(w, 0x00000001);
   w_emit(w, 0x00000001);

   w_pkt7(w, CP_EXEC_CS, 4);
   w_emit(w, 0x00000000);
   w_emit(w, CP_EXEC_CS_1_NGROUPS_X(groups[0]));
   w_emit(w, CP_EXEC_CS_2_NGROUPS_Y(groups[1]));
   w_emit(w, CP_EXEC_CS_3_NGROUPS_Z(groups[2]));

   w_cache_flush_ts(w, ts_iova);
   w_wfi(w);
}

/* ---- A530 Graphics (sysmem / BYPASS) ---- */

static enum a3xx_color_swap
tu5_fmt_to_swap(enum tu5_color_fmt fmt)
{
   switch (fmt) {
   case TU5_FMT_B8G8R8A8_UNORM:
      return WXYZ;
   case TU5_FMT_R8G8B8A8_UNORM:
   case TU5_FMT_R8G8B8A8_SRGB:
   default:
      return WZYX;
   }
}

static enum a5xx_vtx_fmt
tu5_vfmt_to_hw(enum tu5_vtx_fmt fmt)
{
   switch (fmt) {
   case TU5_VFMT_R32G32_FLOAT:
      return VFMT5_32_32_FLOAT;
   case TU5_VFMT_R32G32B32_FLOAT:
      return VFMT5_32_32_32_FLOAT;
   case TU5_VFMT_R32G32B32A32_FLOAT:
   default:
      return VFMT5_32_32_32_32_FLOAT;
   }
}

void
tu5_hw_emit_sysmem_begin(struct tu5_cs_writer *w,
                         uint32_t fb_w,
                         uint32_t fb_h,
                         const struct tu5_mrt_desc *mrt0)
{
   /* Match fd5_gmem.c fd5_emit_sysmem_prep() and over.txt */
   w_pkt7(w, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   w_emit(w, 0x00000000);

   w_event_write(w, PC_CCU_INVALIDATE_COLOR, 0);

   w_pkt4(w, REG_A5XX_PC_POWER_CNTL, 1);
   w_emit(w, 0x00000003); /* num_sp_cores (4) - 1 */

   w_pkt4(w, REG_A5XX_VFD_POWER_CNTL, 1);
   w_emit(w, 0x00000003);

   w_wfi(w);
   w_pkt4(w, REG_A5XX_RB_CCU_CNTL, 1);
   w_emit(w, 0x10000000); /* BYPASS mode */

   w_pkt4(w, REG_A5XX_RB_CNTL, 1);
   w_emit(w, A5XX_RB_CNTL_WIDTH(0) | A5XX_RB_CNTL_HEIGHT(0) |
                A5XX_RB_CNTL_BYPASS);

   w_pkt4(w, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   w_emit(w, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));
   w_emit(w, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(fb_w - 1) |
                A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(fb_h - 1));

   w_pkt4(w, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   w_emit(w, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   w_emit(w, A5XX_RB_RESOLVE_CNTL_2_X(fb_w - 1) |
                A5XX_RB_RESOLVE_CNTL_2_Y(fb_h - 1));

   w_pkt4(w, REG_A5XX_RB_WINDOW_OFFSET, 1);
   w_emit(w, A5XX_RB_WINDOW_OFFSET_X(0) | A5XX_RB_WINDOW_OFFSET_Y(0));

   w_pkt4(w, REG_A5XX_VPC_SO_OVERRIDE, 1);
   w_emit(w, 0x00000000);

   w_pkt7(w, CP_SET_VISIBILITY_OVERRIDE, 1);
   w_emit(w, 0x00000001);

   /* Disable depth/stencil & LRZ */
   w_pkt4(w, REG_A5XX_RB_DEPTH_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
   w_emit(w, 0x00000000); /* DEPTH5_NONE */
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_RB_STENCIL_CONTROL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_LRZ_CNTL, 1);
   w_emit(w, 0x00000000);

   /* MRT 0 linear color attachment, MRT 1..7 disabled */
   for (uint32_t i = 0; i < 8; i++) {
      w_pkt4(w, REG_A5XX_RB_MRT_BUF_INFO(i), 5);
      if (i == 0 && mrt0) {
         bool srgb = (mrt0->fmt == TU5_FMT_R8G8B8A8_SRGB);
         enum a3xx_color_swap swap = tu5_fmt_to_swap(mrt0->fmt);
         w_emit(w, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB5_R8G8B8A8_UNORM) |
                      A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
                      A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
                      (srgb ? A5XX_RB_MRT_BUF_INFO_COLOR_SRGB : 0));
         w_emit(w, A5XX_RB_MRT_PITCH(mrt0->pitch));
         w_emit(w, A5XX_RB_MRT_ARRAY_PITCH(mrt0->array_pitch));
         w_emit_qw(w, mrt0->iova);

         w_pkt4(w, REG_A5XX_SP_FS_MRT_REG(0), 1);
         w_emit(w, A5XX_SP_FS_MRT_REG_COLOR_FORMAT(RB5_R8G8B8A8_UNORM) |
                      (srgb ? A5XX_SP_FS_MRT_REG_COLOR_SRGB : 0));
      } else {
         w_emit(w, 0x00000000);
         w_emit(w, 0x00000000);
         w_emit(w, 0x00000000);
         w_emit(w, 0x00000000);
         w_emit(w, 0x00000000);
         w_pkt4(w, REG_A5XX_SP_FS_MRT_REG(i), 1);
         w_emit(w, 0x00000000);
      }
      w_pkt4(w, REG_A5XX_RB_MRT_FLAG_BUFFER(i), 4);
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
   }

   /* Single-sample (MSAA disabled) */
   w_pkt4(w, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, 2);
   w_emit(w, A5XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE));
   w_emit(w, A5XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
                A5XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE);
   w_pkt4(w, REG_A5XX_RB_RAS_MSAA_CNTL, 2);
   w_emit(w, A5XX_RB_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE));
   w_emit(w, A5XX_RB_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
                A5XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE);
}

void
tu5_hw_emit_gfx_draw(struct tu5_cs_writer *w,
                     const struct tu5_gfx_prog_info *prog,
                     const struct tu5_viewport_scissor *vp,
                     const struct tu5_vtx_buf_desc *vtx_bufs,
                     uint32_t vtx_buf_cnt,
                     const struct tu5_vtx_attr_desc *vtx_attrs,
                     uint32_t vtx_attr_cnt,
                     uint32_t vertex_count,
                     uint32_t instance_count,
                     uint32_t first_vertex,
                     uint32_t first_instance)
{
   /* Viewport & scissor (Vulkan NDC z in [0, 1], y downward) */
   float xscale = vp->width * 0.5f;
   float xoffset = vp->x + vp->width * 0.5f;
   float yscale = vp->height * 0.5f;
   float yoffset = vp->y + vp->height * 0.5f;
   float zscale = vp->max_depth - vp->min_depth;
   float zoffset = vp->min_depth;

   w_pkt4(w, REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   w_emit(w, fui(xoffset));
   w_emit(w, fui(xscale));
   w_emit(w, fui(yoffset));
   w_emit(w, fui(yscale));
   w_emit(w, fui(zoffset));
   w_emit(w, fui(zscale));

   uint32_t sx0 = vp->sc_x > 0 ? (uint32_t) vp->sc_x : 0;
   uint32_t sy0 = vp->sc_y > 0 ? (uint32_t) vp->sc_y : 0;
   uint32_t sx1 = vp->sc_w ? (sx0 + vp->sc_w - 1) : 0;
   uint32_t sy1 = vp->sc_h ? (sy0 + vp->sc_h - 1) : 0;

   w_pkt4(w, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, 2);
   w_emit(w, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(sx0) |
                A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(sy0));
   w_emit(w, A5XX_GRAS_SC_SCREEN_SCISSOR_BR_0_X(sx1) |
                A5XX_GRAS_SC_SCREEN_SCISSOR_BR_0_Y(sy1));

   w_pkt4(w, REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, 2);
   w_emit(w, A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(sx0) |
                A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(sy0));
   w_emit(w, A5XX_GRAS_SC_VIEWPORT_SCISSOR_BR_0_X(sx1) |
                A5XX_GRAS_SC_VIEWPORT_SCISSOR_BR_0_Y(sy1));

   /* Rasterizer & blend state (no cull, no blend, opaque copy to RT0) */
   w_pkt4(w, REG_A5XX_GRAS_CL_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_SU_CNTL, 1);
   w_emit(w, A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(0.5f));
   w_pkt4(w, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   w_emit(w, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                A5XX_GRAS_SU_POINT_MINMAX_MAX(1.0f));
   w_emit(w, A5XX_GRAS_SU_POINT_SIZE(1.0f));
   w_pkt4(w, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_PC_RASTER_CNTL, 1);
   w_emit(w, 0x00000012);

   w_pkt4(w, REG_A5XX_RB_MRT_CONTROL(0), 2);
   w_emit(w, A5XX_RB_MRT_CONTROL_ROP_CODE(ROP_COPY) |
                A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE(0xf));
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_RB_BLEND_CNTL, 1);
   w_emit(w, A5XX_RB_BLEND_CNTL_SAMPLE_MASK(0xffff));
   w_pkt4(w, REG_A5XX_SP_BLEND_CNTL, 1);
   w_emit(w, A5XX_SP_BLEND_CNTL_UNK8);

   uint32_t num_rts = prog->num_rts ? prog->num_rts : 1;
   w_pkt4(w, REG_A5XX_RB_FS_OUTPUT_CNTL, 2);
   w_emit(w, A5XX_RB_FS_OUTPUT_CNTL_MRT(num_rts));
   w_emit(w, A5XX_RB_RENDER_COMPONENTS_RT0(0xf));

   /* Shader cache / const partitioning matching fd5_program.c */
   uint32_t vs_instrlen = prog->vs_instrlen;
   uint32_t fs_instrlen = prog->fs_instrlen;
   uint32_t vs_constlen = prog->vs_constlen / 4; /* in 4-vec4 units */
   uint32_t fs_constlen = prog->fs_constlen / 4;
   uint32_t vs_instroff = 0;
   uint32_t fs_instroff = (vs_instrlen + fs_instrlen <= 64) ? (64 - fs_instrlen) : 0;
   if (vs_instrlen + fs_instrlen > 64) {
      vs_instrlen = 0;
      fs_instrlen = 0;
      fs_instroff = 63;
   }
   uint32_t vs_constoff = 0;
   uint32_t fs_constoff = vs_constlen;

   w_pkt4(w, REG_A5XX_HLSQ_VS_CONFIG, 5);
   w_emit(w, A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET(vs_constoff) |
                A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET(vs_instroff) |
                A5XX_HLSQ_VS_CONFIG_ENABLED);
   w_emit(w, A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET(fs_constoff) |
                A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET(fs_instroff) |
                A5XX_HLSQ_FS_CONFIG_ENABLED);
   w_emit(w, A5XX_HLSQ_HS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_HS_CONFIG_SHADEROBJOFFSET(63));
   w_emit(w, A5XX_HLSQ_DS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_DS_CONFIG_SHADEROBJOFFSET(63));
   w_emit(w, A5XX_HLSQ_GS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_GS_CONFIG_SHADEROBJOFFSET(63));

   w_pkt4(w, REG_A5XX_HLSQ_CS_CONFIG, 1);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_HLSQ_VS_CNTL, 5);
   w_emit(w, A5XX_HLSQ_VS_CNTL_INSTRLEN(vs_instrlen));
   w_emit(w, A5XX_HLSQ_FS_CNTL_INSTRLEN(fs_instrlen));
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_SP_VS_CONFIG, 5);
   w_emit(w, A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET(vs_constoff) |
                A5XX_SP_VS_CONFIG_SHADEROBJOFFSET(vs_instroff) |
                A5XX_SP_VS_CONFIG_ENABLED);
   w_emit(w, A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET(fs_constoff) |
                A5XX_SP_FS_CONFIG_SHADEROBJOFFSET(fs_instroff) |
                A5XX_SP_FS_CONFIG_ENABLED);
   w_emit(w, A5XX_SP_HS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_HS_CONFIG_SHADEROBJOFFSET(63));
   w_emit(w, A5XX_SP_DS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_DS_CONFIG_SHADEROBJOFFSET(63));
   w_emit(w, A5XX_SP_GS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_GS_CONFIG_SHADEROBJOFFSET(63));

   w_pkt4(w, REG_A5XX_SP_CS_CONFIG, 1);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_HLSQ_VS_CONSTLEN, 2);
   w_emit(w, vs_constlen);
   w_emit(w, vs_instrlen);
   w_pkt4(w, REG_A5XX_HLSQ_FS_CONSTLEN, 2);
   w_emit(w, fs_constlen);
   w_emit(w, fs_instrlen);
   w_pkt4(w, REG_A5XX_HLSQ_HS_CONSTLEN, 2);
   w_emit(w, 0); w_emit(w, 0);
   w_pkt4(w, REG_A5XX_HLSQ_DS_CONSTLEN, 2);
   w_emit(w, 0); w_emit(w, 0);
   w_pkt4(w, REG_A5XX_HLSQ_GS_CONSTLEN, 2);
   w_emit(w, 0); w_emit(w, 0);
   w_pkt4(w, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   w_emit(w, 0); w_emit(w, 0);

   w_pkt4(w, REG_A5XX_SP_VS_CTRL_REG0, 1);
   w_emit(w, A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(prog->vs_max_half_reg + 1) |
                A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(prog->vs_max_reg + 1) |
                (vs_instrlen ? A5XX_SP_VS_CTRL_REG0_BUFFER : 0) |
                0x2 |
                A5XX_SP_VS_CTRL_REG0_BRANCHSTACK(prog->vs_branchstack_hw) |
                (prog->vs_need_pixlod ? A5XX_SP_VS_CTRL_REG0_PIXLODENABLE : 0));

   /* VS -> FS linkage */
   w_pkt4(w, REG_A5XX_VPC_VAR_DISABLE(0), 4);
   w_emit(w, ~prog->varmask[0]);
   w_emit(w, ~prog->varmask[1]);
   w_emit(w, ~prog->varmask[2]);
   w_emit(w, ~prog->varmask[3]);

   for (uint32_t i = 0, j = 0; i < 16 && j < prog->vs_out_cnt; i++) {
      uint32_t reg = 0;
      w_pkt4(w, REG_A5XX_SP_VS_OUT_REG(i), 1);
      reg |= A5XX_SP_VS_OUT_REG_A_REGID(prog->vs_vars[j].regid);
      reg |= A5XX_SP_VS_OUT_REG_A_COMPMASK(prog->vs_vars[j].compmask);
      j++;
      if (j < prog->vs_out_cnt) {
         reg |= A5XX_SP_VS_OUT_REG_B_REGID(prog->vs_vars[j].regid);
         reg |= A5XX_SP_VS_OUT_REG_B_COMPMASK(prog->vs_vars[j].compmask);
         j++;
      }
      w_emit(w, reg);
   }

   for (uint32_t i = 0, j = 0; i < 8 && j < prog->vs_out_cnt; i++) {
      uint32_t reg = 0;
      w_pkt4(w, REG_A5XX_SP_VS_VPC_DST_REG(i), 1);
      if (j < prog->vs_out_cnt) reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC0(prog->vs_vars[j++].loc);
      if (j < prog->vs_out_cnt) reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC1(prog->vs_vars[j++].loc);
      if (j < prog->vs_out_cnt) reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC2(prog->vs_vars[j++].loc);
      if (j < prog->vs_out_cnt) reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC3(prog->vs_vars[j++].loc);
      w_emit(w, reg);
   }

   w_pkt4(w, REG_A5XX_SP_VS_OBJ_START_LO, 6);
   w_emit_qw(w, prog->vs_iova);
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);
   w_load_shader(w, SB4_VS_SHADER, prog->vs_iova, vs_instrlen);

   w_pkt4(w, REG_A5XX_PC_PRIM_VTX_CNTL, 1);
   w_emit(w, prog->vs_writes_psize ? A5XX_PC_PRIM_VTX_CNTL_PSIZE : 0);

   w_pkt4(w, REG_A5XX_SP_PRIMITIVE_CNTL, 1);
   w_emit(w, A5XX_SP_PRIMITIVE_CNTL_VSOUT(prog->vs_out_cnt));

   w_pkt4(w, REG_A5XX_VPC_CNTL_0, 1);
   w_emit(w, A5XX_VPC_CNTL_0_STRIDE_IN_VPC(prog->vs_max_loc) |
                (prog->fs_total_in > 0 ? A5XX_VPC_CNTL_0_VARYING : 0) |
                0x10000);

   w_pkt4(w, REG_A5XX_PC_PRIMITIVE_CNTL, 1);
   w_emit(w, A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC(prog->vs_max_loc) |
                A5XX_PC_PRIMITIVE_CNTL_PROVOKING_VTX_LAST);

   w_pkt4(w, REG_A5XX_SP_FS_OBJ_START_LO, 6);
   w_emit_qw(w, prog->fs_iova);
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);

   enum a3xx_threadsize fssz = prog->fs_double_threadsize ? FOUR_QUADS : TWO_QUADS;
   w_pkt4(w, REG_A5XX_HLSQ_CONTROL_0_REG, 5);
   w_emit(w, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(fssz) |
                A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(TWO_QUADS) |
                0x00000880);
   w_emit(w, A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD(63));
   w_emit(w, A5XX_HLSQ_CONTROL_2_REG_FACEREGID(prog->face_regid) |
                A5XX_HLSQ_CONTROL_2_REG_SAMPLEID(prog->samp_id_regid) |
                A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK(prog->samp_mask_regid) |
                A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(prog->ij_regid[1]));
   w_emit(w, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(prog->ij_regid[0]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(prog->ij_regid[3]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(prog->ij_regid[2]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(prog->ij_regid[4]));
   w_emit(w, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(prog->coord_regid) |
                A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(prog->zwcoord_regid) |
                A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(prog->ij_regid[2]) |
                A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(prog->ij_regid[5]));

   w_pkt4(w, REG_A5XX_SP_FS_CTRL_REG0, 1);
   w_emit(w, (prog->fs_total_in > 0 ? A5XX_SP_FS_CTRL_REG0_VARYING : 0) |
                0x40002 |
                (fs_instrlen ? A5XX_SP_FS_CTRL_REG0_BUFFER : 0) |
                A5XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
                A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(prog->fs_max_half_reg + 1) |
                A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(prog->fs_max_reg + 1) |
                A5XX_SP_FS_CTRL_REG0_BRANCHSTACK(prog->fs_branchstack_hw) |
                (prog->fs_need_pixlod ? A5XX_SP_FS_CTRL_REG0_PIXLODENABLE : 0));

   w_pkt4(w, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   w_emit(w, 0x020fffff);
   w_pkt4(w, REG_A5XX_VPC_GS_SIV_CNTL, 1);
   w_emit(w, 0x0000ffff);
   w_pkt4(w, REG_A5XX_SP_SP_CNTL, 1);
   w_emit(w, 0x00000010);

   uint32_t interp_mask =
      (tu5_valid_reg(prog->ij_regid[0]) ? A5XX_GRAS_CNTL_IJ_PERSP_PIXEL : 0) |
      (tu5_valid_reg(prog->ij_regid[3]) ? A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL : 0) |
      (prog->fragcoord_compmask ?
         (A5XX_GRAS_CNTL_COORD_MASK(prog->fragcoord_compmask) | A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL) : 0);
   w_pkt4(w, REG_A5XX_GRAS_CNTL, 1);
   w_emit(w, interp_mask);
   w_pkt4(w, REG_A5XX_RB_RENDER_CONTROL0, 2);
   w_emit(w, interp_mask);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_SP_FS_OUTPUT_CNTL, 1);
   w_emit(w, A5XX_SP_FS_OUTPUT_CNTL_MRT(num_rts) |
                A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID(TU5_REG_INVALID) |
                A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID(TU5_REG_INVALID));

   w_pkt4(w, REG_A5XX_SP_FS_OUTPUT_REG(0), 8);
   for (uint32_t i = 0; i < 8; i++) {
      uint32_t r = (i < num_rts && tu5_valid_reg(prog->color_regid[i])) ? prog->color_regid[i] : 0;
      w_emit(w, A5XX_SP_FS_OUTPUT_REG_REGID(r) |
                   (prog->color_half[i] ? A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION : 0));
   }

   w_pkt4(w, REG_A5XX_VPC_PACK, 1);
   w_emit(w, A5XX_VPC_PACK_NUMNONPOSVAR(prog->fs_total_in) |
                A5XX_VPC_PACK_PSIZELOC(prog->psize_loc));

   w_pkt4(w, REG_A5XX_GRAS_VS_CL_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_VPC_CLIP_CNTL, 1);
   w_emit(w, A5XX_VPC_CLIP_CNTL_CLIP_MASK(0) |
                A5XX_VPC_CLIP_CNTL_CLIP_DIST_03_LOC(0xff) |
                A5XX_VPC_CLIP_CNTL_CLIP_DIST_47_LOC(0xff));
   w_pkt4(w, REG_A5XX_PC_CLIP_CNTL, 1);
   w_emit(w, 0x00000000);

   w_load_shader(w, SB4_FS_SHADER, prog->fs_iova, fs_instrlen);

   /* Constant pools */
   if (prog->vs_const_dwords > 0)
      w_load_consts(w, SB4_VS_SHADER, prog->vs_consts, prog->vs_const_dwords);
   if (prog->fs_const_dwords > 0)
      w_load_consts(w, SB4_FS_SHADER, prog->fs_consts, prog->fs_const_dwords);

   /* Vertex fetch */
   uint32_t emitted = 0;
   for (uint32_t i = 0; i < vtx_attr_cnt; i++) {
      const struct tu5_vtx_attr_desc *a = &vtx_attrs[i];
      if (!a->compmask || a->binding >= vtx_buf_cnt)
         continue;
      const struct tu5_vtx_buf_desc *vb = &vtx_bufs[a->binding];
      uint64_t addr = vb->iova + a->offset;
      uint32_t sz = vb->size > a->offset ? (vb->size - a->offset) : 0;

      w_pkt4(w, REG_A5XX_VFD_FETCH(emitted), 4);
      w_emit_qw(w, addr);
      w_emit(w, sz);
      w_emit(w, vb->stride);

      w_pkt4(w, REG_A5XX_VFD_DECODE(emitted), 2);
      w_emit(w, A5XX_VFD_DECODE_INSTR_IDX(emitted) |
                   A5XX_VFD_DECODE_INSTR_FORMAT(tu5_vfmt_to_hw(a->fmt)) |
                   A5XX_VFD_DECODE_INSTR_SWAP(WZYX) |
                   A5XX_VFD_DECODE_INSTR_UNK30 |
                   A5XX_VFD_DECODE_INSTR_FLOAT);
      w_emit(w, 0x00000001); /* STEP_RATE */

      w_pkt4(w, REG_A5XX_VFD_DEST_CNTL(emitted), 1);
      w_emit(w, A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK(a->compmask) |
                   A5XX_VFD_DEST_CNTL_INSTR_REGID(a->regid));
      emitted++;
   }

   w_pkt4(w, REG_A5XX_VFD_CONTROL_0, 1);
   w_emit(w, A5XX_VFD_CONTROL_0_VTXCNT(emitted));

   w_pkt4(w, REG_A5XX_VFD_CONTROL_1, 5);
   w_emit(w, A5XX_VFD_CONTROL_1_REGID4VTX(prog->vtx_id_regid) |
                A5XX_VFD_CONTROL_1_REGID4INST(prog->inst_id_regid) |
                0x00fc0000);
   w_emit(w, 0x0000fcfc);
   w_emit(w, 0x0000fcfc);
   w_emit(w, 0x000000fc);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_VFD_INDEX_OFFSET, 2);
   w_emit(w, first_vertex);
   w_emit(w, first_instance);

   w_pkt4(w, REG_A5XX_PC_RESTART_INDEX, 1);
   w_emit(w, 0xffffffff);

   w_pkt4(w, REG_A5XX_RB_RENDER_CNTL, 1);
   w_emit(w, 0x00000008);
   w_pkt4(w, REG_A5XX_GRAS_SC_CNTL, 1);
   w_emit(w, 0x00000008);

   w_pkt7(w, CP_DRAW_INDX_OFFSET, 3);
   w_emit(w, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(DI_PT_TRILIST) |
                CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY) |
                CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(INDEX4_SIZE_32_BIT));
   w_emit(w, instance_count);
   w_emit(w, vertex_count);
}

void
tu5_hw_emit_sysmem_end(struct tu5_cs_writer *w, uint64_t ts_iova)
{
   w_pkt7(w, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   w_emit(w, 0x00000000);

   w_event_write(w, PC_CCU_FLUSH_COLOR_TS, ts_iova);
   w_event_write(w, PC_CCU_FLUSH_DEPTH_TS, ts_iova);
   w_cache_flush_ts(w, ts_iova);
   w_wfi(w);
}
