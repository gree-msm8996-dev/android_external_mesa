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

#include "util/format/u_format.h"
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

/* ---- Authoritative A5xx hardware format table (from fd5_format.c) ---- */

struct tu5_hw_fmt_entry {
   bool present;
   enum a5xx_vtx_fmt vtx;
   enum a5xx_tex_fmt tex;
   enum a5xx_color_fmt rb;
   enum a3xx_color_swap swap;
};

static struct tu5_hw_fmt_entry
tu5_lookup_fmt(enum pipe_format pfmt)
{
   switch (pfmt) {
   case PIPE_FORMAT_R8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_UNORM, TFMT5_8_UNORM, RB5_R8_UNORM, WZYX };
   case PIPE_FORMAT_R8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_UNORM, RB5_R8_UNORM, WZYX };
   case PIPE_FORMAT_R8_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_SNORM, TFMT5_8_SNORM, RB5_R8_SNORM, WZYX };
   case PIPE_FORMAT_R8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_UINT, TFMT5_8_UINT, RB5_R8_UINT, WZYX };
   case PIPE_FORMAT_R8_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_SINT, TFMT5_8_SINT, RB5_R8_SINT, WZYX };
   case PIPE_FORMAT_R8_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_S8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_UINT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_UNORM, TFMT5_16_UNORM, RB5_R16_UNORM, WZYX };
   case PIPE_FORMAT_R16_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_SNORM, TFMT5_16_SNORM, RB5_R16_SNORM, WZYX };
   case PIPE_FORMAT_R16_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_UINT, TFMT5_16_UINT, RB5_R16_UINT, WZYX };
   case PIPE_FORMAT_R16_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_SINT, TFMT5_16_SINT, RB5_R16_SINT, WZYX };
   case PIPE_FORMAT_R16_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_FLOAT, TFMT5_16_FLOAT, RB5_R16_FLOAT, WZYX };
   case PIPE_FORMAT_Z16_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_16_UNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_UNORM, TFMT5_8_8_UNORM, RB5_R8G8_UNORM, WZYX };
   case PIPE_FORMAT_R8G8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_8_UNORM, RB5_R8G8_UNORM, WZYX };
   case PIPE_FORMAT_R8G8_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_SNORM, TFMT5_8_8_SNORM, RB5_R8G8_SNORM, WZYX };
   case PIPE_FORMAT_R8G8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_UINT, TFMT5_8_8_UINT, RB5_R8G8_UINT, WZYX };
   case PIPE_FORMAT_R8G8_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_SINT, TFMT5_8_8_SINT, RB5_R8G8_SINT, WZYX };
   case PIPE_FORMAT_R8G8_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_B5G6R5_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_5_6_5_UNORM, RB5_R5G6B5_UNORM, WXYZ };
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_5_5_5_1_UNORM, RB5_R5G5B5A1_UNORM, WXYZ };
   case PIPE_FORMAT_B4G4R4A4_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_4_4_4_4_UNORM, RB5_R4G4B4A4_UNORM, WXYZ };
   case PIPE_FORMAT_R8G8B8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_UNORM, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_SNORM, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_UINT, TFMT5_32_UINT, RB5_R32_UINT, WZYX };
   case PIPE_FORMAT_R32_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_SINT, TFMT5_32_SINT, RB5_R32_SINT, WZYX };
   case PIPE_FORMAT_R32_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_FLOAT, TFMT5_32_FLOAT, RB5_R32_FLOAT, WZYX };
   case PIPE_FORMAT_R16G16_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_UNORM, TFMT5_16_16_UNORM, RB5_R16G16_UNORM, WZYX };
   case PIPE_FORMAT_R16G16_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_SNORM, TFMT5_16_16_SNORM, RB5_R16G16_SNORM, WZYX };
   case PIPE_FORMAT_R16G16_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_UINT, TFMT5_16_16_UINT, RB5_R16G16_UINT, WZYX };
   case PIPE_FORMAT_R16G16_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_SINT, TFMT5_16_16_SINT, RB5_R16G16_SINT, WZYX };
   case PIPE_FORMAT_R16G16_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_UINT, TFMT5_16_16_UINT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_SINT, TFMT5_16_16_SINT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_FLOAT, TFMT5_16_16_FLOAT, RB5_R16G16_FLOAT, WZYX };
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UNORM, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, WZYX };
   case PIPE_FORMAT_R8G8B8A8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, WZYX };
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_SNORM, TFMT5_8_8_8_8_SNORM, RB5_R8G8B8A8_SNORM, WZYX };
   case PIPE_FORMAT_R8G8B8A8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UINT, TFMT5_8_8_8_8_UINT, RB5_R8G8B8A8_UINT, WZYX };
   case PIPE_FORMAT_R8G8B8A8_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_SINT, TFMT5_8_8_8_8_SINT, RB5_R8G8B8A8_SINT, WZYX };
   case PIPE_FORMAT_R8G8B8A8_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R8G8B8A8_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UNORM, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, WXYZ };
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UNORM, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, WXYZ };
   case PIPE_FORMAT_A8B8G8R8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UNORM, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, XYZW };
   case PIPE_FORMAT_A8B8G8R8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, XYZW };
   case PIPE_FORMAT_A8R8G8B8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_8_8_8_8_UNORM, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, ZYXW };
   case PIPE_FORMAT_A8R8G8B8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_8_8_8_8_UNORM, RB5_R8G8B8A8_UNORM, ZYXW };
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UNORM, TFMT5_10_10_10_2_UNORM, RB5_R10G10B10A2_UNORM, WZYX };
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UNORM, TFMT5_10_10_10_2_UNORM, RB5_R10G10B10A2_UNORM, WXYZ };
   case PIPE_FORMAT_R10G10B10A2_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_SNORM, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_B10G10R10A2_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_SNORM, TFMT5_NONE, RB5_NONE, WXYZ };
   case PIPE_FORMAT_R10G10B10A2_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UINT, TFMT5_10_10_10_2_UINT, RB5_R10G10B10A2_UINT, WZYX };
   case PIPE_FORMAT_B10G10R10A2_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UINT, TFMT5_10_10_10_2_UINT, RB5_R10G10B10A2_UINT, WXYZ };
   case PIPE_FORMAT_R10G10B10A2_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_B10G10R10A2_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_UINT, TFMT5_NONE, RB5_NONE, WXYZ };
   case PIPE_FORMAT_R10G10B10A2_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_B10G10R10A2_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_10_10_10_2_SINT, TFMT5_NONE, RB5_NONE, WXYZ };
   case PIPE_FORMAT_R11G11B10_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_11_11_10_FLOAT, TFMT5_11_11_10_FLOAT, RB5_R11G11B10_FLOAT, WZYX };
   case PIPE_FORMAT_R9G9B9E5_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_9_9_9_E5_FLOAT, RB5_NONE, WZYX };
   case PIPE_FORMAT_Z24X8_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_X8Z24_UNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_X8Z24_UNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_Z32_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_32_FLOAT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_UNORM, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_SNORM, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_FLOAT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_UNORM, TFMT5_16_16_16_16_UNORM, RB5_R16G16B16A16_UNORM, WZYX };
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_SNORM, TFMT5_16_16_16_16_SNORM, RB5_R16G16B16A16_SNORM, WZYX };
   case PIPE_FORMAT_R16G16B16A16_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_UINT, TFMT5_16_16_16_16_UINT, RB5_R16G16B16A16_UINT, WZYX };
   case PIPE_FORMAT_R16G16B16A16_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_SINT, TFMT5_16_16_16_16_SINT, RB5_R16G16B16A16_SINT, WZYX };
   case PIPE_FORMAT_R16G16B16A16_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_UINT, TFMT5_16_16_16_16_UINT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16A16_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_SINT, TFMT5_16_16_16_16_SINT, RB5_NONE, WZYX };
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_16_16_16_16_FLOAT, TFMT5_16_16_16_16_FLOAT, RB5_R16G16B16A16_FLOAT, WZYX };
   case PIPE_FORMAT_R32G32_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_UINT, TFMT5_32_32_UINT, RB5_R32G32_UINT, WZYX };
   case PIPE_FORMAT_R32G32_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_SINT, TFMT5_32_32_SINT, RB5_R32G32_SINT, WZYX };
   case PIPE_FORMAT_R32G32_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_FLOAT, TFMT5_32_32_FLOAT, RB5_R32G32_FLOAT, WZYX };
   case PIPE_FORMAT_R32G32B32_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_FLOAT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32A32_UINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_32_UINT, TFMT5_32_32_32_32_UINT, RB5_R32G32B32A32_UINT, WZYX };
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_32_SINT, TFMT5_32_32_32_32_SINT, RB5_R32G32B32A32_SINT, WZYX };
   case PIPE_FORMAT_R32G32B32A32_USCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_32_UINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32A32_SSCALED:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_32_SINT, TFMT5_NONE, RB5_NONE, WZYX };
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_32_32_32_32_FLOAT, TFMT5_32_32_32_32_FLOAT, RB5_R32G32B32A32_FLOAT, WZYX };
   case PIPE_FORMAT_ETC2_RGB8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGB8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_SRGB8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGB8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_RGB8A1:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGB8A1, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_SRGB8A1:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGB8A1, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_RGBA8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGBA8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_SRGBA8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RGBA8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_R11_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_R11_UNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_R11_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_R11_SNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_RG11_UNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RG11_UNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_ETC2_RG11_SNORM:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ETC2_RG11_SNORM, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_4x4:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_4x4, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_5x4:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_5x4, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_5x5:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_5x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_6x5:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_6x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_6x6:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_6x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x5:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x6:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x5:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x6:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x8:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x10:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x10, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_12x10:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_12x10, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_12x12:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_12x12, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_4x4_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_4x4, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_5x4_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_5x4, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_5x5_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_5x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_6x5_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_6x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_6x6_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_6x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x5_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x6_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_8x8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_8x8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x5_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x5, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x6_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x6, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x8_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x8, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_10x10_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_10x10, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_12x10_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_12x10, RB5_NONE, WZYX };
   case PIPE_FORMAT_ASTC_12x12_SRGB:
      return (struct tu5_hw_fmt_entry) { true, VFMT5_NONE, TFMT5_ASTC_12x12, RB5_NONE, WZYX };
   default:
      return (struct tu5_hw_fmt_entry) { false, VFMT5_NONE, TFMT5_NONE, RB5_NONE, WZYX };
   }
}

static enum a3xx_color_swap
tu5_pfmt_to_swap(enum pipe_format pfmt)
{
   struct tu5_hw_fmt_entry e = tu5_lookup_fmt(pfmt);
   return e.present ? e.swap : WZYX;
}

static enum a5xx_color_fmt
tu5_pfmt_to_rb(enum pipe_format pfmt)
{
   struct tu5_hw_fmt_entry e = tu5_lookup_fmt(pfmt);
   return e.present ? e.rb : RB5_NONE;
}

static enum a5xx_tex_fmt
tu5_pfmt_to_tfmt(enum pipe_format pfmt)
{
   struct tu5_hw_fmt_entry e = tu5_lookup_fmt(pfmt);
   return e.present ? e.tex : TFMT5_NONE;
}

static enum a5xx_vtx_fmt
tu5_pfmt_to_vfmt(enum pipe_format pfmt)
{
   struct tu5_hw_fmt_entry e = tu5_lookup_fmt(pfmt);
   return e.present ? e.vtx : VFMT5_NONE;
}

static enum tu5_color_swap
tu5_hw_swap_to_enum(enum a3xx_color_swap s)
{
   switch (s) {
   case WXYZ: return TU5_SWAP_WXYZ;
   case ZYXW: return TU5_SWAP_ZYXW;
   case XYZW: return TU5_SWAP_XYZW;
   case WZYX:
   default:   return TU5_SWAP_WZYX;
   }
}

bool
tu5_hw_get_fmt_caps(enum pipe_format pfmt, struct tu5_hw_fmt_caps *out)
{
   memset(out, 0, sizeof(*out));
   if (pfmt == PIPE_FORMAT_NONE)
      return false;
   struct tu5_hw_fmt_entry e = tu5_lookup_fmt(pfmt);
   if (!e.present)
      return false;

   out->has_vtx = (e.vtx != VFMT5_NONE);
   out->has_tex = (e.tex != TFMT5_NONE);
   out->has_rb = (e.rb != RB5_NONE);
   out->is_srgb = util_format_is_srgb(pfmt);
   out->is_depth = util_format_has_depth(util_format_description(pfmt));
   out->is_stencil = util_format_has_stencil(util_format_description(pfmt));
   out->is_compressed = util_format_is_compressed(pfmt);
   out->is_sint = util_format_is_pure_sint(pfmt);
   out->is_uint = util_format_is_pure_uint(pfmt);
   out->is_int = out->is_sint || out->is_uint;
   out->swap = (uint8_t) tu5_hw_swap_to_enum(e.swap);
   return true;
}

static enum a5xx_depth_format
tu5_dfmt_to_hw(enum tu5_depth_fmt fmt)
{
   switch (fmt) {
   case TU5_DFMT_D16_UNORM:
      return DEPTH5_16;
   case TU5_DFMT_D24_UNORM_S8_UINT:
      return DEPTH5_24_8;
   case TU5_DFMT_D32_SFLOAT:
      return DEPTH5_32;
   case TU5_DFMT_NONE:
   default:
      return DEPTH5_NONE;
   }
}

static enum pc_di_primtype
tu5_prim_to_hw(enum tu5_prim_type prim)
{
   switch (prim) {
   case TU5_PRIM_POINT_LIST:
      return DI_PT_POINTLIST;
   case TU5_PRIM_LINE_LIST:
      return DI_PT_LINELIST;
   case TU5_PRIM_LINE_STRIP:
      return DI_PT_LINESTRIP;
   case TU5_PRIM_TRIANGLE_STRIP:
      return DI_PT_TRISTRIP;
   case TU5_PRIM_TRIANGLE_FAN:
      return DI_PT_TRIFAN;
   case TU5_PRIM_TRIANGLE_LIST:
   default:
      return DI_PT_TRILIST;
   }
}

static enum adreno_compare_func
tu5_cmp_to_hw(enum tu5_compare_op op)
{
   switch (op) {
   case TU5_CMP_NEVER:            return FUNC_NEVER;
   case TU5_CMP_LESS:             return FUNC_LESS;
   case TU5_CMP_EQUAL:            return FUNC_EQUAL;
   case TU5_CMP_LESS_OR_EQUAL:    return FUNC_LEQUAL;
   case TU5_CMP_GREATER:          return FUNC_GREATER;
   case TU5_CMP_NOT_EQUAL:        return FUNC_NOTEQUAL;
   case TU5_CMP_GREATER_OR_EQUAL: return FUNC_GEQUAL;
   case TU5_CMP_ALWAYS:
   default:                       return FUNC_ALWAYS;
   }
}

static enum adreno_rb_blend_factor
tu5_bf_to_hw(enum tu5_blend_factor f)
{
   switch (f) {
   case TU5_BF_ZERO:                     return FACTOR_ZERO;
   case TU5_BF_ONE:                      return FACTOR_ONE;
   case TU5_BF_SRC_COLOR:                return FACTOR_SRC_COLOR;
   case TU5_BF_ONE_MINUS_SRC_COLOR:      return FACTOR_ONE_MINUS_SRC_COLOR;
   case TU5_BF_DST_COLOR:                return FACTOR_DST_COLOR;
   case TU5_BF_ONE_MINUS_DST_COLOR:      return FACTOR_ONE_MINUS_DST_COLOR;
   case TU5_BF_SRC_ALPHA:                return FACTOR_SRC_ALPHA;
   case TU5_BF_ONE_MINUS_SRC_ALPHA:      return FACTOR_ONE_MINUS_SRC_ALPHA;
   case TU5_BF_DST_ALPHA:                return FACTOR_DST_ALPHA;
   case TU5_BF_ONE_MINUS_DST_ALPHA:      return FACTOR_ONE_MINUS_DST_ALPHA;
   case TU5_BF_CONSTANT_COLOR:           return FACTOR_CONSTANT_COLOR;
   case TU5_BF_ONE_MINUS_CONSTANT_COLOR: return FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case TU5_BF_CONSTANT_ALPHA:           return FACTOR_CONSTANT_ALPHA;
   case TU5_BF_ONE_MINUS_CONSTANT_ALPHA: return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case TU5_BF_SRC_ALPHA_SATURATE:       return FACTOR_SRC_ALPHA_SATURATE;
   default:                              return FACTOR_ONE;
   }
}

static enum a3xx_rb_blend_opcode
tu5_bo_to_hw(enum tu5_blend_op op)
{
   switch (op) {
   case TU5_BO_SUBTRACT:         return BLEND_SRC_MINUS_DST;
   case TU5_BO_REVERSE_SUBTRACT: return BLEND_DST_MINUS_SRC;
   case TU5_BO_MIN:              return BLEND_MIN_DST_SRC;
   case TU5_BO_MAX:              return BLEND_MAX_DST_SRC;
   case TU5_BO_ADD:
   default:                      return BLEND_DST_PLUS_SRC;
   }
}

static enum a3xx_rop_code
tu5_rop_to_hw(enum tu5_logic_op op)
{
   switch (op) {
   case TU5_ROP_CLEAR:         return ROP_CLEAR;
   case TU5_ROP_NOR:           return ROP_NOR;
   case TU5_ROP_AND_INVERTED:  return ROP_AND_INVERTED;
   case TU5_ROP_COPY_INVERTED: return ROP_COPY_INVERTED;
   case TU5_ROP_AND_REVERSE:   return ROP_AND_REVERSE;
   case TU5_ROP_INVERT:        return ROP_INVERT;
   case TU5_ROP_XOR:           return ROP_XOR;
   case TU5_ROP_NAND:          return ROP_NAND;
   case TU5_ROP_AND:           return ROP_AND;
   case TU5_ROP_EQUIV:         return ROP_EQUIV;
   case TU5_ROP_NOOP:          return ROP_NOOP;
   case TU5_ROP_OR_INVERTED:   return ROP_OR_INVERTED;
   case TU5_ROP_OR_REVERSE:    return ROP_OR_REVERSE;
   case TU5_ROP_OR:            return ROP_OR;
   case TU5_ROP_SET:           return ROP_SET;
   case TU5_ROP_COPY:
   default:                    return ROP_COPY;
   }
}

static enum adreno_pa_su_sc_draw
tu5_poly_to_hw(enum tu5_poly_mode m)
{
   switch (m) {
   case TU5_POLY_POINT: return PC_DRAW_POINTS;
   case TU5_POLY_LINE:  return PC_DRAW_LINES;
   case TU5_POLY_FILL:
   default:             return PC_DRAW_TRIANGLES;
   }
}

static enum a5xx_tex_filter
tu5_filter_to_hw(enum tu5_tex_filter f, bool aniso)
{
   if (f == TU5_FILTER_LINEAR)
      return aniso ? A5XX_TEX_ANISO : A5XX_TEX_LINEAR;
   return A5XX_TEX_NEAREST;
}

static enum a5xx_tex_clamp
tu5_wrap_to_hw(enum tu5_tex_wrap wrap)
{
   switch (wrap) {
   case TU5_WRAP_REPEAT:          return A5XX_TEX_REPEAT;
   case TU5_WRAP_CLAMP_TO_EDGE:   return A5XX_TEX_CLAMP_TO_EDGE;
   case TU5_WRAP_MIRROR_REPEAT:   return A5XX_TEX_MIRROR_REPEAT;
   case TU5_WRAP_CLAMP_TO_BORDER: return A5XX_TEX_CLAMP_TO_BORDER;
   case TU5_WRAP_MIRROR_CLAMP:    return A5XX_TEX_MIRROR_CLAMP;
   default:                       return A5XX_TEX_CLAMP_TO_EDGE;
   }
}

static enum a5xx_tex_swiz
tu5_swiz_to_hw(enum tu5_tex_swiz s)
{
   switch (s) {
   case TU5_SWIZ_X:    return A5XX_TEX_X;
   case TU5_SWIZ_Y:    return A5XX_TEX_Y;
   case TU5_SWIZ_Z:    return A5XX_TEX_Z;
   case TU5_SWIZ_W:    return A5XX_TEX_W;
   case TU5_SWIZ_ZERO: return A5XX_TEX_ZERO;
   case TU5_SWIZ_ONE:  return A5XX_TEX_ONE;
   default:            return A5XX_TEX_X;
   }
}

/* ---- State load helpers ---- */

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

static void
w_load_ssbos(struct tu5_cs_writer *w,
             enum a4xx_state_block sb,
             const struct tu5_ssbo_desc *ssbos,
             uint32_t ssbo_cnt)
{
   if (!ssbo_cnt)
      return;
   /* Unlike a6xx, A5xx SSBO size is in bytes. */
   w_pkt7(w, CP_LOAD_STATE4, 3 + 2 * ssbo_cnt);
   w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                CP_LOAD_STATE4_0_NUM_UNIT(ssbo_cnt));
   w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < ssbo_cnt; i++) {
      uint32_t sz = ssbos[i].size;
      w_emit(w, A5XX_SSBO_1_0_WIDTH(sz & 0xffffu));
      w_emit(w, A5XX_SSBO_1_1_HEIGHT(sz >> 16));
   }

   w_pkt7(w, CP_LOAD_STATE4, 3 + 2 * ssbo_cnt);
   w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                CP_LOAD_STATE4_0_NUM_UNIT(ssbo_cnt));
   w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_UBO) |
                CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < ssbo_cnt; i++)
      w_emit_qw(w, ssbos[i].iova);
}

static void
w_load_textures(struct tu5_cs_writer *w,
                enum a4xx_state_block sb,
                const struct tu5_sampler_desc *samps,
                uint32_t samp_cnt,
                const struct tu5_tex_desc *texs,
                uint32_t tex_cnt)
{
   /* Match fd5_emit.c emit_textures() and copy.txt:804-833 */
   if (samp_cnt > 0) {
      w_pkt7(w, CP_LOAD_STATE4, 3 + 4 * samp_cnt);
      w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                   CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                   CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                   CP_LOAD_STATE4_0_NUM_UNIT(samp_cnt));
      w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                   CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < samp_cnt; i++) {
         const struct tu5_sampler_desc *s = &samps[i];
         float min_lod = s->mip_linear ? s->min_lod : MIN2(s->min_lod, 0.125f);
         float max_lod = s->mip_linear ? s->max_lod : MIN2(s->max_lod, 0.125f);
         unsigned aniso = 0;
         if (s->aniso_enable && s->max_anisotropy >= 2.0f) {
            unsigned a = (unsigned) s->max_anisotropy;
            aniso = util_last_bit(MIN2(a >> 1, 8u));
         }
         uint32_t samp0 =
            (s->mip_linear ? A5XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0) |
            A5XX_TEX_SAMP_0_XY_MAG(tu5_filter_to_hw(s->mag_filter, aniso != 0)) |
            A5XX_TEX_SAMP_0_XY_MIN(tu5_filter_to_hw(s->min_filter, aniso != 0)) |
            A5XX_TEX_SAMP_0_ANISO((enum a5xx_tex_aniso) aniso) |
            A5XX_TEX_SAMP_0_WRAP_S(tu5_wrap_to_hw(s->wrap_s)) |
            A5XX_TEX_SAMP_0_WRAP_T(tu5_wrap_to_hw(s->wrap_t)) |
            A5XX_TEX_SAMP_0_WRAP_R(tu5_wrap_to_hw(s->wrap_r)) |
            A5XX_TEX_SAMP_0_LOD_BIAS(s->lod_bias);
         uint32_t samp1 =
            (s->unnormalized_coords ? A5XX_TEX_SAMP_1_UNNORM_COORDS : 0) |
            A5XX_TEX_SAMP_1_MIN_LOD(min_lod) |
            A5XX_TEX_SAMP_1_MAX_LOD(max_lod);
         if (s->compare_enable)
            samp1 |= A5XX_TEX_SAMP_1_COMPARE_FUNC(tu5_cmp_to_hw(s->compare_op));
         w_emit(w, samp0);
         w_emit(w, samp1);
         w_emit(w, 0x00000000); /* BCOLOR_OFFSET = 0 */
         w_emit(w, 0x00000000);
      }
   }

   if (tex_cnt > 0) {
      w_pkt7(w, CP_LOAD_STATE4, 3 + 12 * tex_cnt);
      w_emit(w, CP_LOAD_STATE4_0_DST_OFF(0) |
                   CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                   CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                   CP_LOAD_STATE4_0_NUM_UNIT(tex_cnt));
      w_emit(w, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                   CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      w_emit(w, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < tex_cnt; i++) {
         const struct tu5_tex_desc *t = &texs[i];
         if (!t->valid) {
            for (int k = 0; k < 12; k++)
               w_emit(w, 0x00000000);
            continue;
         }
         uint32_t tc0 =
            A5XX_TEX_CONST_0_TILE_MODE(TILE5_LINEAR) |
            A5XX_TEX_CONST_0_FMT(tu5_pfmt_to_tfmt(t->fmt)) |
            A5XX_TEX_CONST_0_SWAP(tu5_pfmt_to_swap(t->fmt)) |
            A5XX_TEX_CONST_0_SAMPLES(MSAA_ONE) |
            A5XX_TEX_CONST_0_MIPLVLS(t->miplevels ? (t->miplevels - 1) : 0) |
            A5XX_TEX_CONST_0_SWIZ_X(tu5_swiz_to_hw(t->swiz[0])) |
            A5XX_TEX_CONST_0_SWIZ_Y(tu5_swiz_to_hw(t->swiz[1])) |
            A5XX_TEX_CONST_0_SWIZ_Z(tu5_swiz_to_hw(t->swiz[2])) |
            A5XX_TEX_CONST_0_SWIZ_W(tu5_swiz_to_hw(t->swiz[3])) |
            (util_format_is_srgb(t->fmt) ? A5XX_TEX_CONST_0_SRGB : 0);
         uint32_t tc1 = A5XX_TEX_CONST_1_WIDTH(t->width) |
                        A5XX_TEX_CONST_1_HEIGHT(t->height);
         uint32_t tc2 = A5XX_TEX_CONST_2_PITCHALIGN(t->pitchalign) |
                        A5XX_TEX_CONST_2_PITCH(t->pitch) |
                        A5XX_TEX_CONST_2_TYPE(A5XX_TEX_2D);
         uint32_t tc3 = A5XX_TEX_CONST_3_ARRAY_PITCH(t->array_pitch);
         uint32_t tc4 = (uint32_t) (t->iova & 0xffffffffu);
         uint32_t tc5 = (uint32_t) (t->iova >> 32) |
                        A5XX_TEX_CONST_5_DEPTH(t->depth ? t->depth : 1);
         w_emit(w, tc0);
         w_emit(w, tc1);
         w_emit(w, tc2);
         w_emit(w, tc3);
         w_emit(w, tc4);
         w_emit(w, tc5);
         w_emit(w, 0x00000000); /* 6 */
         w_emit(w, 0x00000000); /* 7 */
         w_emit(w, 0x00000000); /* 8 */
         w_emit(w, 0x00000000); /* 9 */
         w_emit(w, 0x00000000); /* 10 */
         w_emit(w, 0x00000000); /* 11 */
      }
   }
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
                     const struct tu5_stage_resources *cs_res,
                     const uint32_t groups[3],
                     uint64_t ts_iova)
{
   enum a3xx_threadsize thrsz = prog->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   uint32_t instrlen = prog->instrlen;
   if (instrlen > 32)
      instrlen = 0;

   assert(prog->constlen % 4 == 0);
   uint32_t constlen = prog->constlen / 4;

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

   uint32_t cs_tex_cnt = cs_res ? cs_res->tex_cnt : 0;
   if (cs_res && (cs_res->samp_cnt || cs_res->tex_cnt)) {
      w_load_textures(w, SB4_CS_TEX,
                      cs_res->samps, cs_res->samp_cnt,
                      cs_res->texs, cs_res->tex_cnt);
      w_pkt4(w, REG_A5XX_TPL1_VS_TEX_COUNT, 4);
      w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);
      w_pkt4(w, REG_A5XX_TPL1_FS_TEX_COUNT, 1);
      w_emit(w, 0);
   }
   w_pkt4(w, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   w_emit(w, cs_tex_cnt);

   if (cs_res && cs_res->ssbo_cnt)
      w_load_ssbos(w, SB4_CS_SSBO, cs_res->ssbos, cs_res->ssbo_cnt);

   w_wfi(w);
   if (cs_res && cs_res->const_dwords)
      w_load_consts(w, SB4_CS_SHADER, cs_res->consts, cs_res->const_dwords);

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

void
tu5_hw_emit_sysmem_begin(struct tu5_cs_writer *w,
                         uint32_t fb_w,
                         uint32_t fb_h,
                         const struct tu5_mrt_desc *mrts,
                         uint32_t mrt_cnt,
                         const struct tu5_zs_desc *zs)
{
   /* Match fd5_gmem.c fd5_emit_sysmem_prep() and over.txt */
   w_pkt7(w, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   w_emit(w, 0x00000000);

   w_event_write(w, PC_CCU_INVALIDATE_COLOR, 0);
   w_event_write(w, PC_CCU_INVALIDATE_DEPTH, 0);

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

   w_pkt4(w, REG_A5XX_VSC_RESOLVE_CNTL, 2);
   w_emit(w, A5XX_VSC_RESOLVE_CNTL_X(fb_w) | A5XX_VSC_RESOLVE_CNTL_Y(fb_h));
   w_emit(w, 0x00000000); /* UNKNOWN_0CDE */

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

   /* Depth/stencil buffer */
   if (zs && zs->fmt != TU5_DFMT_NONE) {
      enum a5xx_depth_format dfmt = tu5_dfmt_to_hw(zs->fmt);
      w_pkt4(w, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      w_emit(w, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));
      w_emit_qw(w, zs->iova);
      w_emit(w, A5XX_RB_DEPTH_BUFFER_PITCH(zs->pitch));
      w_emit(w, A5XX_RB_DEPTH_BUFFER_ARRAY_PITCH(zs->array_pitch));

      w_pkt4(w, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
      w_emit(w, A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));
   } else {
      w_pkt4(w, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      w_emit(w, 0x00000000); /* DEPTH5_NONE */
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
      w_emit(w, 0x00000000);
      w_pkt4(w, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
      w_emit(w, 0x00000000);
   }

   w_pkt4(w, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE_LO, 3);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);

   w_pkt4(w, REG_A5XX_GRAS_LRZ_BUFFER_BASE_LO, 3);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE_LO, 2);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_RB_STENCIL_CONTROL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_LRZ_CNTL, 1);
   w_emit(w, 0x00000000);

   /* MRT 0..7 linear color attachments */
   for (uint32_t i = 0; i < 8; i++) {
      w_pkt4(w, REG_A5XX_RB_MRT_BUF_INFO(i), 5);
      if (mrts && i < mrt_cnt && mrts[i].valid && mrts[i].iova != 0) {
         enum pipe_format pf = mrts[i].fmt;
         bool srgb = util_format_is_srgb(pf);
         bool sint = util_format_is_pure_sint(pf);
         bool uint_fmt = util_format_is_pure_uint(pf);
         enum a5xx_color_fmt rbfmt = tu5_pfmt_to_rb(pf);
         enum a3xx_color_swap swap = tu5_pfmt_to_swap(pf);
         w_emit(w, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(rbfmt) |
                      A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
                      A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
                      (srgb ? A5XX_RB_MRT_BUF_INFO_COLOR_SRGB : 0));
         w_emit(w, A5XX_RB_MRT_PITCH(mrts[i].pitch));
         w_emit(w, A5XX_RB_MRT_ARRAY_PITCH(mrts[i].array_pitch));
         w_emit_qw(w, mrts[i].iova);

         w_pkt4(w, REG_A5XX_SP_FS_MRT_REG(i), 1);
         w_emit(w, A5XX_SP_FS_MRT_REG_COLOR_FORMAT(rbfmt) |
                      (sint ? A5XX_SP_FS_MRT_REG_COLOR_SINT : 0) |
                      (uint_fmt ? A5XX_SP_FS_MRT_REG_COLOR_UINT : 0) |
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
tu5_hw_emit_sysmem_clear(struct tu5_cs_writer *w,
                         uint32_t clear_color_mask,
                         const uint32_t packed_colors[8][4],
                         bool clear_depth,
                         bool clear_stencil,
                         uint32_t packed_zs,
                         uint64_t ts_iova)
{
   if (!clear_color_mask && !clear_depth && !clear_stencil)
      return;

   /* Match fd5_draw.c fd5_clear() */
   w_pkt4(w, REG_A5XX_RB_RENDER_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_SC_CNTL, 1);
   w_emit(w, 0x00000008);

   for (uint32_t i = 0; i < 8; i++) {
      if (!(clear_color_mask & (1u << i)))
         continue;
      w_pkt4(w, REG_A5XX_RB_BLIT_CNTL, 1);
      w_emit(w, A5XX_RB_BLIT_CNTL_BUF((enum a5xx_blit_buf) (BLIT_MRT0 + i)));

      w_pkt4(w, REG_A5XX_RB_CLEAR_CNTL, 1);
      w_emit(w, A5XX_RB_CLEAR_CNTL_FAST_CLEAR |
                   A5XX_RB_CLEAR_CNTL_MASK(0xf));

      w_pkt4(w, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
      w_emit(w, packed_colors[i][0]);
      w_emit(w, packed_colors[i][1]);
      w_emit(w, packed_colors[i][2]);
      w_emit(w, packed_colors[i][3]);

      w_event_write(w, BLIT, ts_iova);
   }

   if (clear_depth || clear_stencil) {
      uint32_t mask = (clear_depth ? 0x1u : 0x0u) |
                      (clear_stencil ? 0x2u : 0x0u);
      w_pkt4(w, REG_A5XX_RB_BLIT_CNTL, 1);
      w_emit(w, A5XX_RB_BLIT_CNTL_BUF(BLIT_ZS));

      w_pkt4(w, REG_A5XX_RB_CLEAR_CNTL, 1);
      w_emit(w, A5XX_RB_CLEAR_CNTL_FAST_CLEAR |
                   A5XX_RB_CLEAR_CNTL_MASK(mask));

      w_pkt4(w, REG_A5XX_RB_CLEAR_COLOR_DW0, 1);
      w_emit(w, packed_zs);

      w_event_write(w, BLIT, ts_iova);
   }

   /* Disable fast clear so subsequent draws behave normally */
   w_pkt4(w, REG_A5XX_RB_CLEAR_CNTL, 1);
   w_emit(w, 0x00000000);
}

void
tu5_hw_emit_gfx_draw(struct tu5_cs_writer *w,
                     const struct tu5_gfx_prog_info *prog,
                     const struct tu5_viewport_scissor *vp,
                     const struct tu5_vtx_buf_desc *vtx_bufs,
                     uint32_t vtx_buf_cnt,
                     const struct tu5_vtx_attr_desc *vtx_attrs,
                     uint32_t vtx_attr_cnt,
                     const struct tu5_stage_resources *vs_res,
                     const struct tu5_stage_resources *fs_res,
                     const struct tu5_draw_info *draw)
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

   /* Rasterizer state */
   w_pkt4(w, REG_A5XX_GRAS_CL_CNTL, 1);
   w_emit(w, 0x00000000);

   float lw = prog->rast.line_width > 0.0f ? prog->rast.line_width : 1.0f;
   lw = CLAMP(lw, 1.0f, 127.5f);
   uint32_t su_cntl = A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(lw * 0.5f);
   if (prog->rast.cull_mode == TU5_CULL_FRONT || prog->rast.cull_mode == TU5_CULL_BOTH)
      su_cntl |= A5XX_GRAS_SU_CNTL_CULL_FRONT;
   if (prog->rast.cull_mode == TU5_CULL_BACK || prog->rast.cull_mode == TU5_CULL_BOTH)
      su_cntl |= A5XX_GRAS_SU_CNTL_CULL_BACK;
   if (prog->rast.front_cw)
      su_cntl |= A5XX_GRAS_SU_CNTL_FRONT_CW;
   if (prog->rast.depth_bias_enable)
      su_cntl |= A5XX_GRAS_SU_CNTL_POLY_OFFSET;
   w_pkt4(w, REG_A5XX_GRAS_SU_CNTL, 1);
   w_emit(w, su_cntl);

   w_pkt4(w, REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE, 3);
   w_emit(w, fui(prog->rast.depth_bias_enable ? prog->rast.depth_bias_slope : 0.0f));
   w_emit(w, fui(prog->rast.depth_bias_enable ? prog->rast.depth_bias_constant : 0.0f));
   w_emit(w, fui(prog->rast.depth_bias_enable ? prog->rast.depth_bias_clamp : 0.0f));

   float psize_max = prog->vs_writes_psize ? 4092.0f : 1.0f;
   w_pkt4(w, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   w_emit(w, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                A5XX_GRAS_SU_POINT_MINMAX_MAX(psize_max));
   w_emit(w, A5XX_GRAS_SU_POINT_SIZE(1.0f));
   w_pkt4(w, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 1);
   w_emit(w, 0x00000000);
   enum adreno_pa_su_sc_draw ptype = tu5_poly_to_hw(prog->rast.poly_mode);
   uint32_t pc_rast = A5XX_PC_RASTER_CNTL_POLYMODE_FRONT_PTYPE(ptype) |
                      A5XX_PC_RASTER_CNTL_POLYMODE_BACK_PTYPE(ptype);
   if (prog->rast.poly_mode != TU5_POLY_FILL)
      pc_rast |= A5XX_PC_RASTER_CNTL_POLYMODE_ENABLE;
   w_pkt4(w, REG_A5XX_PC_RASTER_CNTL, 1);
   w_emit(w, pc_rast);

   /* Depth state */
   uint32_t depth_cntl = A5XX_RB_DEPTH_CNTL_ZFUNC(tu5_cmp_to_hw(prog->zsa.depth_op));
   if (prog->zsa.depth_test)
      depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_TEST_ENABLE | A5XX_RB_DEPTH_CNTL_Z_READ_ENABLE;
   if (prog->zsa.depth_write)
      depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE;
   w_pkt4(w, REG_A5XX_RB_DEPTH_CNTL, 1);
   w_emit(w, depth_cntl);
   w_pkt4(w, REG_A5XX_RB_DEPTH_PLANE_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 1);
   w_emit(w, 0x00000000);

   /* Blend state (up to 8 MRTs, independentBlend, logicOp) */
   const struct tu5_blend_state *bl = &prog->blend;
   enum a3xx_rop_code rop = bl->logic_op_enable ? tu5_rop_to_hw(bl->logic_op) : ROP_COPY;
   uint32_t num_rts = prog->num_rts ? MIN2(prog->num_rts, 8u) : 1u;
   uint32_t blend_mask = 0;
   for (uint32_t i = 0; i < 8; i++) {
      const struct tu5_mrt_blend_state *m =
         bl->independent_blend ? &bl->mrt[i] : &bl->mrt[0];
      uint32_t mrt_ctrl = A5XX_RB_MRT_CONTROL_ROP_CODE(rop) |
                          (bl->logic_op_enable ? A5XX_RB_MRT_CONTROL_ROP_ENABLE : 0) |
                          A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE(
                             i < num_rts ? (m->write_mask & 0xf) : 0);
      uint32_t mrt_blend = 0;
      if (i < num_rts && m->enable && !bl->logic_op_enable) {
         mrt_ctrl |= A5XX_RB_MRT_CONTROL_BLEND | A5XX_RB_MRT_CONTROL_BLEND2;
         mrt_blend =
            A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(tu5_bf_to_hw(m->src_rgb)) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(tu5_bo_to_hw(m->op_rgb)) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(tu5_bf_to_hw(m->dst_rgb)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(tu5_bf_to_hw(m->src_alpha)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(tu5_bo_to_hw(m->op_alpha)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(tu5_bf_to_hw(m->dst_alpha));
         blend_mask |= (1u << i);
      }
      w_pkt4(w, REG_A5XX_RB_MRT_CONTROL(i), 2);
      w_emit(w, mrt_ctrl);
      w_emit(w, mrt_blend);
   }
   w_pkt4(w, REG_A5XX_RB_BLEND_CNTL, 1);
   w_emit(w, A5XX_RB_BLEND_CNTL_ENABLE_BLEND(blend_mask) |
                (bl->independent_blend ? A5XX_RB_BLEND_CNTL_INDEPENDENT_BLEND : 0) |
                A5XX_RB_BLEND_CNTL_SAMPLE_MASK(0xffff));
   w_pkt4(w, REG_A5XX_SP_BLEND_CNTL, 1);
   w_emit(w, A5XX_SP_BLEND_CNTL_ENABLE_BLEND(blend_mask) |
                A5XX_SP_BLEND_CNTL_UNK8);

   w_pkt4(w, REG_A5XX_RB_BLEND_RED, 8);
   const float *bc = bl->constants;
   w_emit(w, A5XX_RB_BLEND_RED_FLOAT(bc[0]) |
                A5XX_RB_BLEND_RED_UINT((uint32_t) (CLAMP(bc[0], 0.f, 1.f) * 0xff)) |
                A5XX_RB_BLEND_RED_SINT((uint32_t) (int32_t) (CLAMP(bc[0], -1.f, 1.f) * 0x7f)));
   w_emit(w, A5XX_RB_BLEND_RED_F32(bc[0]));
   w_emit(w, A5XX_RB_BLEND_GREEN_FLOAT(bc[1]) |
                A5XX_RB_BLEND_GREEN_UINT((uint32_t) (CLAMP(bc[1], 0.f, 1.f) * 0xff)) |
                A5XX_RB_BLEND_GREEN_SINT((uint32_t) (int32_t) (CLAMP(bc[1], -1.f, 1.f) * 0x7f)));
   w_emit(w, A5XX_RB_BLEND_GREEN_F32(bc[1]));
   w_emit(w, A5XX_RB_BLEND_BLUE_FLOAT(bc[2]) |
                A5XX_RB_BLEND_BLUE_UINT((uint32_t) (CLAMP(bc[2], 0.f, 1.f) * 0xff)) |
                A5XX_RB_BLEND_BLUE_SINT((uint32_t) (int32_t) (CLAMP(bc[2], -1.f, 1.f) * 0x7f)));
   w_emit(w, A5XX_RB_BLEND_BLUE_F32(bc[2]));
   w_emit(w, A5XX_RB_BLEND_ALPHA_FLOAT(bc[3]) |
                A5XX_RB_BLEND_ALPHA_UINT((uint32_t) (CLAMP(bc[3], 0.f, 1.f) * 0xff)) |
                A5XX_RB_BLEND_ALPHA_SINT((uint32_t) (int32_t) (CLAMP(bc[3], -1.f, 1.f) * 0x7f)));
   w_emit(w, A5XX_RB_BLEND_ALPHA_F32(bc[3]));

   uint32_t render_comps = 0;
   for (uint32_t i = 0; i < num_rts; i++)
      render_comps |= (0xfu << (i * 4u));
   w_pkt4(w, REG_A5XX_RB_FS_OUTPUT_CNTL, 2);
   w_emit(w, A5XX_RB_FS_OUTPUT_CNTL_MRT(num_rts));
   w_emit(w, render_comps);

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
   w_emit(w, A5XX_HLSQ_VS_CNTL_INSTRLEN(vs_instrlen) |
                (prog->vs_has_ssbo ? A5XX_HLSQ_VS_CNTL_SSBO_ENABLE : 0));
   w_emit(w, A5XX_HLSQ_FS_CNTL_INSTRLEN(fs_instrlen) |
                (prog->fs_has_ssbo ? A5XX_HLSQ_FS_CNTL_SSBO_ENABLE : 0));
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
                A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(prog->ij_regid[2]));
   w_emit(w, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(prog->ij_regid[0]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(prog->ij_regid[3]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(prog->ij_regid[1]) |
                A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID(prog->ij_regid[4]));
   w_emit(w, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(prog->coord_regid) |
                A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(prog->zwcoord_regid) |
                A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(prog->ij_regid[5]) |
                A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(TU5_REG_INVALID));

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
      (tu5_valid_reg(prog->ij_regid[1]) ? A5XX_GRAS_CNTL_IJ_PERSP_CENTROID : 0) |
      (tu5_valid_reg(prog->ij_regid[3]) ? A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL : 0) |
      (tu5_valid_reg(prog->ij_regid[4]) ? A5XX_GRAS_CNTL_IJ_LINEAR_CENTROID : 0) |
      (tu5_valid_reg(prog->ij_regid[5]) ? A5XX_GRAS_CNTL_IJ_PERSP_SAMPLE : 0) |
      (prog->fragcoord_compmask ?
         (A5XX_GRAS_CNTL_COORD_MASK(prog->fragcoord_compmask) | A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL) : 0) |
      (prog->fs_frag_face ? A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL : 0);
   w_pkt4(w, REG_A5XX_GRAS_CNTL, 1);
   w_emit(w, interp_mask);
   w_pkt4(w, REG_A5XX_RB_RENDER_CONTROL0, 2);
   w_emit(w, interp_mask);
   w_emit(w, (tu5_valid_reg(prog->samp_mask_regid) ? A5XX_RB_RENDER_CONTROL1_SAMPLEMASK : 0) |
                (prog->fs_frag_face ? A5XX_RB_RENDER_CONTROL1_FACENESS : 0) |
                (tu5_valid_reg(prog->samp_id_regid) ? A5XX_RB_RENDER_CONTROL1_SAMPLEID : 0));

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

   w_pkt4(w, REG_A5XX_VPC_VARYING_INTERP_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      w_emit(w, prog->vinterp[i]);
   w_pkt4(w, REG_A5XX_VPC_VARYING_PS_REPL_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      w_emit(w, prog->vpsrepl[i]);

   w_pkt4(w, REG_A5XX_GRAS_VS_CL_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_VPC_CLIP_CNTL, 1);
   w_emit(w, A5XX_VPC_CLIP_CNTL_CLIP_MASK(0) |
                A5XX_VPC_CLIP_CNTL_CLIP_DIST_03_LOC(0xff) |
                A5XX_VPC_CLIP_CNTL_CLIP_DIST_47_LOC(0xff));
   w_pkt4(w, REG_A5XX_PC_CLIP_CNTL, 1);
   w_emit(w, 0x00000000);

   w_load_shader(w, SB4_FS_SHADER, prog->fs_iova, fs_instrlen);

   /* Per-stage constants, SSBOs, and TPL1 textures/samplers */
   if (vs_res) {
      w_load_consts(w, SB4_VS_SHADER, vs_res->consts, vs_res->const_dwords);
      if (vs_res->ssbo_cnt)
         w_load_ssbos(w, SB4_SSBO, vs_res->ssbos, vs_res->ssbo_cnt);
      if (vs_res->samp_cnt || vs_res->tex_cnt)
         w_load_textures(w, SB4_VS_TEX, vs_res->samps, vs_res->samp_cnt,
                         vs_res->texs, vs_res->tex_cnt);
   }
   w_pkt4(w, REG_A5XX_TPL1_VS_TEX_COUNT, 1);
   w_emit(w, vs_res ? vs_res->tex_cnt : 0);

   if (fs_res) {
      w_load_consts(w, SB4_FS_SHADER, fs_res->consts, fs_res->const_dwords);
      if (fs_res->ssbo_cnt)
         w_load_ssbos(w, SB4_SSBO, fs_res->ssbos, fs_res->ssbo_cnt);
      if (fs_res->samp_cnt || fs_res->tex_cnt)
         w_load_textures(w, SB4_FS_TEX, fs_res->samps, fs_res->samp_cnt,
                         fs_res->texs, fs_res->tex_cnt);
   }
   w_pkt4(w, REG_A5XX_TPL1_FS_TEX_COUNT, 1);
   w_emit(w, fs_res ? fs_res->tex_cnt : 0);
   w_pkt4(w, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   w_emit(w, 0);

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
                   A5XX_VFD_DECODE_INSTR_FORMAT(tu5_pfmt_to_vfmt(a->fmt)) |
                   A5XX_VFD_DECODE_INSTR_SWAP(tu5_pfmt_to_swap(a->fmt)) |
                   A5XX_VFD_DECODE_INSTR_UNK30 |
                   (a->is_int ? 0 : A5XX_VFD_DECODE_INSTR_FLOAT));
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
   w_emit(w, (uint32_t) draw->vertex_offset);
   w_emit(w, draw->first_instance);

   w_pkt4(w, REG_A5XX_PC_RESTART_INDEX, 1);
   w_emit(w, 0xffffffff);

   w_pkt4(w, REG_A5XX_RB_RENDER_CNTL, 1);
   w_emit(w, 0x00000008);
   w_pkt4(w, REG_A5XX_GRAS_SC_CNTL, 1);
   w_emit(w, 0x00000008);

   enum pc_di_primtype pt = tu5_prim_to_hw(draw->prim);
   if (draw->indexed) {
      enum a4xx_index_size idx_sz =
         draw->index_32bit ? INDEX4_SIZE_32_BIT : INDEX4_SIZE_16_BIT;
      w_pkt7(w, CP_DRAW_INDX_OFFSET, 7);
      w_emit(w, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(pt) |
                   CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
                   CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY) |
                   CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_sz));
      w_emit(w, draw->instance_count);
      w_emit(w, draw->count);
      w_emit(w, 0x00000000);
      w_emit_qw(w, draw->index_iova);
      w_emit(w, draw->max_indices);
   } else {
      w_pkt7(w, CP_DRAW_INDX_OFFSET, 3);
      w_emit(w, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(pt) |
                   CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                   CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY) |
                   CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(INDEX4_SIZE_32_BIT));
      w_emit(w, draw->instance_count);
      w_emit(w, draw->count);
   }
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

/* ---- A530 2D Blit Engine (BLIT2D) matching fd5_blitter.c ---- */

void
tu5_hw_emit_blit2d_setup(struct tu5_cs_writer *w)
{
   w_pkt4(w, REG_A5XX_RB_RENDER_CNTL, 1);
   w_emit(w, 0x00000008);
   w_pkt4(w, REG_A5XX_RB_2D_BLIT_CNTL, 1);
   w_emit(w, 0x86000000);
   w_pkt4(w, REG_A5XX_GRAS_2D_BLIT_CNTL, 1);
   w_emit(w, 0x86000000);
   w_pkt4(w, REG_A5XX_UNKNOWN_2184, 1);
   w_emit(w, 0x00000009);
   w_pkt4(w, REG_A5XX_RB_CNTL, 1);
   w_emit(w, A5XX_RB_CNTL_BYPASS);
   w_pkt4(w, REG_A5XX_RB_MODE_CNTL, 1);
   w_emit(w, 0x00000004);
   w_pkt4(w, REG_A5XX_SP_MODE_CNTL, 1);
   w_emit(w, 0x0000000c);
   w_pkt4(w, REG_A5XX_TPL1_MODE_CNTL, 1);
   w_emit(w, 0x00000344);
   w_pkt4(w, REG_A5XX_HLSQ_MODE_CNTL, 1);
   w_emit(w, 0x00000002);
   w_pkt4(w, REG_A5XX_GRAS_CL_CNTL, 1);
   w_emit(w, 0x00000181);
}

void
tu5_hw_emit_blit2d_buf_chunk(struct tu5_cs_writer *w,
                             uint64_t src_iova,
                             uint64_t dst_iova,
                             uint32_t size_bytes)
{
   assert(size_bytes > 0 && size_bytes <= (0x4000u - 0x40u));
   uint32_t sshift = (uint32_t) (src_iova & 0x3fu);
   uint32_t dshift = (uint32_t) (dst_iova & 0x3fu);
   uint64_t sbase = src_iova & ~0x3full;
   uint64_t dbase = dst_iova & ~0x3full;
   uint32_t spitch = (sshift + size_bytes + 63u) & ~63u;
   uint32_t dpitch = (dshift + size_bytes + 63u) & ~63u;

   w_pkt7(w, CP_SET_RENDER_MODE, 1);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(BLIT2D));

   w_pkt4(w, REG_A5XX_RB_2D_SRC_INFO, 9);
   w_emit(w, A5XX_RB_2D_SRC_INFO_COLOR_FORMAT(RB5_R8_UNORM) |
                A5XX_RB_2D_SRC_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_RB_2D_SRC_INFO_COLOR_SWAP(WZYX));
   w_emit_qw(w, sbase);
   w_emit(w, A5XX_RB_2D_SRC_SIZE_PITCH(spitch) |
                A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH(128));
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);

   w_pkt4(w, REG_A5XX_GRAS_2D_SRC_INFO, 1);
   w_emit(w, A5XX_GRAS_2D_SRC_INFO_COLOR_FORMAT(RB5_R8_UNORM) |
                A5XX_GRAS_2D_SRC_INFO_COLOR_SWAP(WZYX));

   w_pkt4(w, REG_A5XX_RB_2D_DST_INFO, 9);
   w_emit(w, A5XX_RB_2D_DST_INFO_COLOR_FORMAT(RB5_R8_UNORM) |
                A5XX_RB_2D_DST_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_RB_2D_DST_INFO_COLOR_SWAP(WZYX));
   w_emit_qw(w, dbase);
   w_emit(w, A5XX_RB_2D_DST_SIZE_PITCH(dpitch) |
                A5XX_RB_2D_DST_SIZE_ARRAY_PITCH(128));
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);

   w_pkt4(w, REG_A5XX_GRAS_2D_DST_INFO, 1);
   w_emit(w, A5XX_GRAS_2D_DST_INFO_COLOR_FORMAT(RB5_R8_UNORM) |
                A5XX_GRAS_2D_DST_INFO_COLOR_SWAP(WZYX));

   w_pkt7(w, CP_BLIT, 5);
   w_emit(w, CP_BLIT_0_OP(BLIT_OP_COPY));
   w_emit(w, CP_BLIT_1_SRC_X1(sshift) | CP_BLIT_1_SRC_Y1(0));
   w_emit(w, CP_BLIT_2_SRC_X2(sshift + size_bytes - 1) | CP_BLIT_2_SRC_Y2(0));
   w_emit(w, CP_BLIT_3_DST_X1(dshift) | CP_BLIT_3_DST_Y1(0));
   w_emit(w, CP_BLIT_4_DST_X2(dshift + size_bytes - 1) | CP_BLIT_4_DST_Y2(0));

   w_pkt7(w, CP_SET_RENDER_MODE, 1);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(END2D));
   w_wfi(w);
}

void
tu5_hw_emit_blit2d_img(struct tu5_cs_writer *w,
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
                       uint32_t width, uint32_t height)
{
   enum a5xx_color_fmt sfmt = tu5_pfmt_to_rb(src_fmt);
   enum a5xx_color_fmt dfmt = tu5_pfmt_to_rb(dst_fmt);
   enum a3xx_color_swap sswap = tu5_pfmt_to_swap(src_fmt);
   enum a3xx_color_swap dswap = tu5_pfmt_to_swap(dst_fmt);

   w_pkt7(w, CP_SET_RENDER_MODE, 1);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(BLIT2D));

   w_pkt4(w, REG_A5XX_RB_2D_SRC_INFO, 9);
   w_emit(w, A5XX_RB_2D_SRC_INFO_COLOR_FORMAT(sfmt) |
                A5XX_RB_2D_SRC_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_RB_2D_SRC_INFO_COLOR_SWAP(sswap));
   w_emit_qw(w, src_iova);
   w_emit(w, A5XX_RB_2D_SRC_SIZE_PITCH(src_pitch) |
                A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH(src_array_pitch));
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);

   w_pkt4(w, REG_A5XX_GRAS_2D_SRC_INFO, 1);
   w_emit(w, A5XX_GRAS_2D_SRC_INFO_COLOR_FORMAT(sfmt) |
                A5XX_GRAS_2D_SRC_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_GRAS_2D_SRC_INFO_COLOR_SWAP(sswap));

   w_pkt4(w, REG_A5XX_RB_2D_DST_INFO, 9);
   w_emit(w, A5XX_RB_2D_DST_INFO_COLOR_FORMAT(dfmt) |
                A5XX_RB_2D_DST_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_RB_2D_DST_INFO_COLOR_SWAP(dswap));
   w_emit_qw(w, dst_iova);
   w_emit(w, A5XX_RB_2D_DST_SIZE_PITCH(dst_pitch) |
                A5XX_RB_2D_DST_SIZE_ARRAY_PITCH(dst_array_pitch));
   w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0); w_emit(w, 0);

   w_pkt4(w, REG_A5XX_GRAS_2D_DST_INFO, 1);
   w_emit(w, A5XX_GRAS_2D_DST_INFO_COLOR_FORMAT(dfmt) |
                A5XX_GRAS_2D_DST_INFO_TILE_MODE(TILE5_LINEAR) |
                A5XX_GRAS_2D_DST_INFO_COLOR_SWAP(dswap));

   w_pkt7(w, CP_BLIT, 5);
   w_emit(w, CP_BLIT_0_OP(BLIT_OP_COPY));
   w_emit(w, CP_BLIT_1_SRC_X1(sx) | CP_BLIT_1_SRC_Y1(sy));
   w_emit(w, CP_BLIT_2_SRC_X2(sx + width - 1) | CP_BLIT_2_SRC_Y2(sy + height - 1));
   w_emit(w, CP_BLIT_3_DST_X1(dx) | CP_BLIT_3_DST_Y1(dy));
   w_emit(w, CP_BLIT_4_DST_X2(dx + width - 1) | CP_BLIT_4_DST_Y2(dy + height - 1));

   w_pkt7(w, CP_SET_RENDER_MODE, 1);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(END2D));
   w_wfi(w);
}

void
tu5_hw_emit_blit2d_fini(struct tu5_cs_writer *w, uint64_t ts_iova)
{
   /* Return CP from END2D back to BYPASS before subsequent 3D/compute work. */
   w_pkt7(w, CP_SET_RENDER_MODE, 5);
   w_emit(w, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);
   w_emit(w, 0x00000000);

   /* Restore 3D/compute mode registers clobbered by BLIT2D setup */
   w_pkt4(w, REG_A5XX_RB_MODE_CNTL, 1);
   w_emit(w, 0x00000044);
   w_pkt4(w, REG_A5XX_SP_MODE_CNTL, 1);
   w_emit(w, 0x0000001e);
   w_pkt4(w, REG_A5XX_TPL1_MODE_CNTL, 1);
   w_emit(w, 0x00000544);
   w_pkt4(w, REG_A5XX_HLSQ_MODE_CNTL, 1);
   w_emit(w, 0x00000001);
   w_pkt4(w, REG_A5XX_GRAS_CL_CNTL, 1);
   w_emit(w, 0x00000000);
   w_pkt4(w, REG_A5XX_RB_RENDER_CNTL, 1);
   w_emit(w, 0x00000008);

   w_cache_flush_ts(w, ts_iova);
   w_uche_invalidate(w);
   w_wfi(w);
}

void
tu5_hw_emit_mem_write(struct tu5_cs_writer *w,
                      uint64_t dst_iova,
                      const uint32_t *dwords,
                      uint32_t count)
{
   if (!count)
      return;
   w_pkt7(w, CP_MEM_WRITE, 2 + count);
   w_emit_qw(w, dst_iova);
   for (uint32_t i = 0; i < count; i++)
      w_emit(w, dwords[i]);
}
