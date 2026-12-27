/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 *
 * Milestone 1 + 2A + 2B A5xx (Adreno 530) compute + sysmem graphics Vulkan 1.0 backend.
 */

#include "tu_common.h"

#include "tu_buffer.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_descriptor_set.h"
#include "tu_device.h"
#include "tu_knl.h"
#include "tu_pipeline.h"

#include "a5xx/tu5_hw.h"
#include "a5xx/tu5_vk.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "drm-uapi/drm_fourcc.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
#include "util/bitscan.h"
#include "util/log.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"
#include "vk_format.h"
#include "vk_android.h"
#include "vk_descriptor_update_template.h"
#include "vk_image.h"
#include "vk_pipeline.h"

#define TU5_MAX_SSBOS     32
#define TU5_MAX_UBOS      16
#define TU5_MAX_VTX_BUFS  16
#define TU5_MAX_VTX_ATTRS 16

/* Must fit inside Turnip's >= 64-byte descriptor slot stride. */
struct tu5_desc_slot {
   uint64_t iova;
   uint64_t size;
   void *bo_or_view;
   void *sampler;
   uint64_t bo_offset;
   uint32_t type;
   uint32_t valid;
};
static_assert(sizeof(struct tu5_desc_slot) <= 64, "tu5_desc_slot too large");

struct tu5_binding_ref {
   uint32_t set;
   uint32_t binding;
};

struct tu5_stage_maps {
   struct tu5_binding_ref ssbo_map[TU5_MAX_SSBOS];
   uint32_t ssbo_count;
   struct tu5_binding_ref ubo_map[TU5_MAX_UBOS];
   uint32_t ubo_count;
   struct tu5_binding_ref tex_map[TU5_MAX_TEXTURES];
   uint32_t tex_count;
   struct tu5_binding_ref samp_map[TU5_MAX_SAMPLERS];
   uint32_t samp_count;
   uint32_t pc_vec4s;
};

struct tu5_compute_pipeline {
   struct ir3_shader *shader;
   struct ir3_shader_variant *variant;
   struct tu_bo *shader_bo;
   struct tu5_cs_prog_info prog;
   struct tu5_stage_maps maps;
};

struct tu5_gfx_pipeline {
   struct ir3_shader *vs_shader;
   struct ir3_shader *fs_shader;
   struct ir3_shader_variant *vs;
   struct ir3_shader_variant *fs;
   struct tu_bo *vs_bo;
   struct tu_bo *fs_bo;
   struct tu5_gfx_prog_info prog;
   struct tu5_stage_maps vs_maps;
   struct tu5_stage_maps fs_maps;
   struct tu5_vtx_attr_desc vtx_attrs[TU5_MAX_VTX_ATTRS];
   uint32_t vtx_attr_cnt;
   uint32_t binding_strides[TU5_MAX_VTX_BUFS];
   bool has_static_vp;
   bool has_static_sc;
   struct tu5_viewport_scissor static_vp;
   enum tu5_prim_type prim;
};

struct tu5_image {
   struct vk_image vk;
   VkFormat format;
   enum pipe_format pipe_fmt;
   struct tu5_hw_fmt_caps caps;
   VkExtent3D extent;
   bool is_depth;
   enum tu5_depth_fmt depth_fmt;
   uint32_t blocksize;
   uint32_t blockwidth;
   uint32_t blockheight;
   uint32_t mip_levels;
   uint32_t array_layers;
   uint32_t pitch;
   uint32_t pitchalign; /* log2(pitch_align_bytes) - 6 */
   uint32_t array_pitch;
   uint64_t bo_offset;
   uint64_t size;
   uint64_t iova;
   struct tu_bo *bo;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu5_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)

struct tu5_image_view {
   struct vk_object_base base;
   struct tu5_image *image;
   VkFormat format;
   enum tu5_tex_swiz swiz[4];
};

struct tu5_sampler {
   struct vk_object_base base;
   struct tu5_sampler_desc desc;
};

struct tu5_render_pass {
   struct vk_object_base base;
   uint32_t attachment_count;
   VkFormat formats[16];
   VkAttachmentLoadOp load_ops[16];
   VkAttachmentLoadOp stencil_load_ops[16];
   uint32_t color_att_count;
   uint32_t color_att_indices[8];
   uint32_t ds_att_idx;
};

struct tu5_framebuffer {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   uint32_t attachment_count;
   struct tu5_image_view *attachments[16];
};

struct tu5_cmd_state {
   struct tu_pipeline *compute_pipeline;
   struct tu_pipeline *gfx_pipeline;
   struct tu_descriptor_set *sets[MAX_SETS];
   uint32_t dynamic_offsets[MAX_SETS][MAX_DYNAMIC_UNIFORM_BUFFERS + MAX_DYNAMIC_STORAGE_BUFFERS];
   uint8_t push_constants[MAX_PUSH_CONSTANTS_SIZE];

   bool in_render_pass;
   struct tu5_render_pass *rp;
   struct tu5_framebuffer *fb;
   struct tu_buffer *vtx_bufs[TU5_MAX_VTX_BUFS];
   VkDeviceSize vtx_offsets[TU5_MAX_VTX_BUFS];
   struct tu_buffer *idx_buf;
   VkDeviceSize idx_offset;
   bool idx_32bit;
   bool has_dyn_vp;
   bool has_dyn_sc;
   struct tu5_viewport_scissor dyn_vp;
};

/* ---- Format & enum conversion helpers ---- */

static bool
tu5_vk_to_depth_fmt(VkFormat fmt, enum tu5_depth_fmt *out, uint32_t *out_cpp)
{
   switch (fmt) {
   case VK_FORMAT_D16_UNORM:
      *out = TU5_DFMT_D16_UNORM;
      *out_cpp = 2;
      return true;
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      *out = TU5_DFMT_D24_UNORM_S8_UINT;
      *out_cpp = 4;
      return true;
   case VK_FORMAT_D32_SFLOAT:
      *out = TU5_DFMT_D32_SFLOAT;
      *out_cpp = 4;
      return true;
   default:
      return false;
   }
}

static enum tu5_logic_op
tu5_vk_to_rop(VkLogicOp op)
{
   switch (op) {
   case VK_LOGIC_OP_CLEAR:         return TU5_ROP_CLEAR;
   case VK_LOGIC_OP_AND:           return TU5_ROP_AND;
   case VK_LOGIC_OP_AND_REVERSE:   return TU5_ROP_AND_REVERSE;
   case VK_LOGIC_OP_COPY:          return TU5_ROP_COPY;
   case VK_LOGIC_OP_AND_INVERTED:  return TU5_ROP_AND_INVERTED;
   case VK_LOGIC_OP_NO_OP:         return TU5_ROP_NOOP;
   case VK_LOGIC_OP_XOR:           return TU5_ROP_XOR;
   case VK_LOGIC_OP_OR:            return TU5_ROP_OR;
   case VK_LOGIC_OP_NOR:           return TU5_ROP_NOR;
   case VK_LOGIC_OP_EQUIVALENT:    return TU5_ROP_EQUIV;
   case VK_LOGIC_OP_INVERT:        return TU5_ROP_INVERT;
   case VK_LOGIC_OP_OR_REVERSE:    return TU5_ROP_OR_REVERSE;
   case VK_LOGIC_OP_COPY_INVERTED: return TU5_ROP_COPY_INVERTED;
   case VK_LOGIC_OP_OR_INVERTED:   return TU5_ROP_OR_INVERTED;
   case VK_LOGIC_OP_NAND:          return TU5_ROP_NAND;
   case VK_LOGIC_OP_SET:           return TU5_ROP_SET;
   default:                        return TU5_ROP_COPY;
   }
}

static enum tu5_poly_mode
tu5_vk_to_poly_mode(VkPolygonMode m)
{
   switch (m) {
   case VK_POLYGON_MODE_POINT: return TU5_POLY_POINT;
   case VK_POLYGON_MODE_LINE:  return TU5_POLY_LINE;
   case VK_POLYGON_MODE_FILL:
   default:                    return TU5_POLY_FILL;
   }
}

static bool
tu5_blit2d_ok_fmt(enum pipe_format pfmt, const struct tu5_hw_fmt_caps *caps)
{
   if (!caps->has_rb || caps->is_compressed || caps->is_depth || caps->is_stencil)
      return false;
   switch (pfmt) {
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_SNORM:
   case PIPE_FORMAT_B10G10R10A2_UINT:
      return false;
   default:
      return true;
   }
}

static enum tu5_prim_type
tu5_vk_to_prim(VkPrimitiveTopology topo)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return TU5_PRIM_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:      return TU5_PRIM_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return TU5_PRIM_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return TU5_PRIM_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:   return TU5_PRIM_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:                                   return TU5_PRIM_TRIANGLE_LIST;
   }
}

static enum tu5_compare_op
tu5_vk_to_cmp(VkCompareOp op)
{
   switch (op) {
   case VK_COMPARE_OP_NEVER:            return TU5_CMP_NEVER;
   case VK_COMPARE_OP_LESS:             return TU5_CMP_LESS;
   case VK_COMPARE_OP_EQUAL:            return TU5_CMP_EQUAL;
   case VK_COMPARE_OP_LESS_OR_EQUAL:    return TU5_CMP_LESS_OR_EQUAL;
   case VK_COMPARE_OP_GREATER:          return TU5_CMP_GREATER;
   case VK_COMPARE_OP_NOT_EQUAL:        return TU5_CMP_NOT_EQUAL;
   case VK_COMPARE_OP_GREATER_OR_EQUAL: return TU5_CMP_GREATER_OR_EQUAL;
   case VK_COMPARE_OP_ALWAYS:
   default:                             return TU5_CMP_ALWAYS;
   }
}

static enum tu5_blend_factor
tu5_vk_to_bf(VkBlendFactor f)
{
   switch (f) {
   case VK_BLEND_FACTOR_ZERO:                     return TU5_BF_ZERO;
   case VK_BLEND_FACTOR_ONE:                      return TU5_BF_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR:                return TU5_BF_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:      return TU5_BF_ONE_MINUS_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR:                return TU5_BF_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:      return TU5_BF_ONE_MINUS_DST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA:                return TU5_BF_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:      return TU5_BF_ONE_MINUS_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA:                return TU5_BF_DST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:      return TU5_BF_ONE_MINUS_DST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:           return TU5_BF_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return TU5_BF_ONE_MINUS_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:           return TU5_BF_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return TU5_BF_ONE_MINUS_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:       return TU5_BF_SRC_ALPHA_SATURATE;
   default:                                       return TU5_BF_ONE;
   }
}

static enum tu5_blend_op
tu5_vk_to_bo(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_SUBTRACT:         return TU5_BO_SUBTRACT;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return TU5_BO_REVERSE_SUBTRACT;
   case VK_BLEND_OP_MIN:              return TU5_BO_MIN;
   case VK_BLEND_OP_MAX:              return TU5_BO_MAX;
   case VK_BLEND_OP_ADD:
   default:                           return TU5_BO_ADD;
   }
}

static enum tu5_tex_wrap
tu5_vk_to_wrap(VkSamplerAddressMode m)
{
   switch (m) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:               return TU5_WRAP_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:      return TU5_WRAP_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:        return TU5_WRAP_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:      return TU5_WRAP_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return TU5_WRAP_MIRROR_CLAMP;
   default:                                           return TU5_WRAP_CLAMP_TO_EDGE;
   }
}

static enum tu5_tex_swiz
tu5_vk_to_swiz(VkComponentSwizzle sw, enum tu5_tex_swiz ident)
{
   switch (sw) {
   case VK_COMPONENT_SWIZZLE_ZERO:     return TU5_SWIZ_ZERO;
   case VK_COMPONENT_SWIZZLE_ONE:      return TU5_SWIZ_ONE;
   case VK_COMPONENT_SWIZZLE_R:        return TU5_SWIZ_X;
   case VK_COMPONENT_SWIZZLE_G:        return TU5_SWIZ_Y;
   case VK_COMPONENT_SWIZZLE_B:        return TU5_SWIZ_Z;
   case VK_COMPONENT_SWIZZLE_A:        return TU5_SWIZ_W;
   case VK_COMPONENT_SWIZZLE_IDENTITY:
   default:                            return ident;
   }
}

static void
tu5_pack_clear_color(enum pipe_format pfmt,
                     uint8_t swap,
                     const VkClearColorValue *c,
                     uint32_t out_dw[4])
{
   union util_color uc = {};
   union pipe_color_union swapped = {};
   switch (swap) {
   case TU5_SWAP_WXYZ:
      swapped.ui[2] = c->uint32[0];
      swapped.ui[1] = c->uint32[1];
      swapped.ui[0] = c->uint32[2];
      swapped.ui[3] = c->uint32[3];
      break;
   case TU5_SWAP_ZYXW:
      swapped.ui[3] = c->uint32[0];
      swapped.ui[0] = c->uint32[1];
      swapped.ui[1] = c->uint32[2];
      swapped.ui[2] = c->uint32[3];
      break;
   case TU5_SWAP_XYZW:
      swapped.ui[3] = c->uint32[0];
      swapped.ui[2] = c->uint32[1];
      swapped.ui[1] = c->uint32[2];
      swapped.ui[0] = c->uint32[3];
      break;
   case TU5_SWAP_WZYX:
   default:
      swapped.ui[0] = c->uint32[0];
      swapped.ui[1] = c->uint32[1];
      swapped.ui[2] = c->uint32[2];
      swapped.ui[3] = c->uint32[3];
      break;
   }
   util_pack_color_union(pfmt, &uc, &swapped);
   out_dw[0] = uc.ui[0];
   out_dw[1] = uc.ui[1];
   out_dw[2] = uc.ui[2];
   out_dw[3] = uc.ui[3];
}

static uint32_t
tu5_pack_clear_zs(enum tu5_depth_fmt fmt, const VkClearDepthStencilValue *ds)
{
   double d = CLAMP((double) ds->depth, 0.0, 1.0);
   uint32_t s = ds->stencil & 0xffu;
   switch (fmt) {
   case TU5_DFMT_D16_UNORM:
      return (uint32_t) CLAMP(d * 65535.0 + 0.5, 0.0, 65535.0) & 0xffffu;
   case TU5_DFMT_D24_UNORM_S8_UINT:
      return ((uint32_t) CLAMP(d * 16777215.0 + 0.5, 0.0, 16777215.0) & 0xffffffu) |
             (s << 24);
   case TU5_DFMT_D32_SFLOAT:
      return fui(ds->depth);
   default:
      return 0;
   }
}

/* ---- Command buffer private state hooks ---- */

static struct tu5_cmd_state *
tu5_get_cmd_state(struct tu_cmd_buffer *cmd_buffer)
{
   if (!cmd_buffer->a5xx_priv) {
      cmd_buffer->a5xx_priv = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                                        sizeof(struct tu5_cmd_state), 8,
                                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   }
   return (struct tu5_cmd_state *) cmd_buffer->a5xx_priv;
}

void
tu5_cmd_buffer_reset_priv(struct tu_cmd_buffer *cmd_buffer)
{
   if (cmd_buffer->a5xx_priv)
      memset(cmd_buffer->a5xx_priv, 0, sizeof(struct tu5_cmd_state));
}

void
tu5_cmd_buffer_destroy_priv(struct tu_cmd_buffer *cmd_buffer)
{
   if (cmd_buffer->a5xx_priv) {
      vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->a5xx_priv);
      cmd_buffer->a5xx_priv = NULL;
   }
}

void
tu5_trace_record_ts(struct u_trace *ut, void *cs, void *timestamps,
                    uint64_t ts_offset_B, uint32_t flags)
{
   /* No-op for A5xx bring-up. */
}

/* ---- Shader BO upload & constant extraction ---- */

static void
tu5_extract_consts(const struct ir3_shader_variant *v,
                   const void *shader_map,
                   uint32_t *out_buf,
                   uint32_t max_dwords,
                   uint32_t *out_dwords)
{
   const struct ir3_const_state *const_state = ir3_const_state(v);
   uint32_t used = 0;

   if (const_state->immediates_count > 0 &&
       v->constlen > const_state->offsets.immediate) {
      uint32_t base = const_state->offsets.immediate;
      uint32_t nvec = MIN2(DIV_ROUND_UP(const_state->immediates_count, 4),
                           v->constlen - base);
      uint32_t start = base * 4;
      uint32_t copy_dwords = MIN2(const_state->immediates_count, nvec * 4);
      if (start + copy_dwords <= max_dwords) {
         memcpy(out_buf + start, const_state->immediates,
                copy_dwords * sizeof(uint32_t));
         used = MAX2(used, (base + nvec) * 4);
      }
   }
   if (v->constant_data_size > 0 &&
       v->constlen > const_state->offsets.immediate) {
      uint32_t start = const_state->offsets.immediate * 4;
      uint32_t max_bytes = (v->constlen - const_state->offsets.immediate) * 16;
      uint32_t copy_bytes = MIN2(v->constant_data_size, max_bytes);
      if (start + (copy_bytes + 3) / 4 <= max_dwords) {
         memcpy(out_buf + start,
                (const uint8_t *) shader_map + v->info.constant_data_offset,
                copy_bytes);
         used = MAX2(used, v->constlen * 4);
      }
   }

   *out_dwords = used;
}

static VkResult
tu5_upload_shader_bo(struct tu_device *dev,
                     struct vk_object_base *owner,
                     struct ir3_shader_variant *v,
                     const char *name,
                     struct tu_bo **out_bo)
{
   void *bin = v->bin;
   if (!bin)
      bin = v->bin = (uint32_t *) ir3_shader_assemble(v);
   if (!bin)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t bo_size = align(v->info.size, 4096);
   VkResult br = tu_bo_init_new(
      dev, owner, out_bo, bo_size,
      (enum tu_bo_alloc_flags) (TU_BO_ALLOC_GPU_READ_ONLY |
                                TU_BO_ALLOC_ALLOW_DUMP |
                                TU_BO_ALLOC_INTERNAL_RESOURCE),
      name);
   if (br == VK_SUCCESS)
      br = tu_bo_map(dev, *out_bo, NULL);
   if (br != VK_SUCCESS) {
      if (*out_bo) {
         tu_bo_finish(dev, *out_bo);
         *out_bo = NULL;
      }
      return br;
   }
   memcpy((*out_bo)->map, bin, v->info.size);
   return VK_SUCCESS;
}

/* ---- Linear VkImage / VkImageView / VkSampler ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateImage(VkDevice _device,
                const VkImageCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkImage *pImage)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   enum pipe_format pfmt = vk_format_to_pipe_format(pCreateInfo->format);
   struct tu5_hw_fmt_caps caps = {};
   enum tu5_depth_fmt dfmt = TU5_DFMT_NONE;
   uint32_t depth_cpp = 0;
   bool is_depth = tu5_vk_to_depth_fmt(pCreateInfo->format, &dfmt, &depth_cpp);

   if (pfmt == PIPE_FORMAT_NONE || (!tu5_hw_get_fmt_caps(pfmt, &caps) && !is_depth))
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
   if (caps.is_depth || caps.is_stencil)
      is_depth = true;

   const struct util_format_description *desc = util_format_description(pfmt);
   uint32_t blocksize = desc->block.bits / 8u;
   if (!blocksize)
      blocksize = depth_cpp ? depth_cpp : 4u;
   uint32_t blockwidth = desc->block.width ? desc->block.width : 1u;
   uint32_t blockheight = desc->block.height ? desc->block.height : 1u;
   uint32_t nblocksx = DIV_ROUND_UP(pCreateInfo->extent.width, blockwidth);
   uint32_t nblocksy = DIV_ROUND_UP(pCreateInfo->extent.height, blockheight);

   struct tu5_image *img = (struct tu5_image *)
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img));
   if (!img)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   img->format = pCreateInfo->format;
   img->pipe_fmt = pfmt;
   img->caps = caps;
   img->extent = pCreateInfo->extent;
   img->is_depth = is_depth;
   img->depth_fmt = dfmt;
   img->blocksize = blocksize;
   img->blockwidth = blockwidth;
   img->blockheight = blockheight;
   img->mip_levels = MAX2(pCreateInfo->mipLevels, 1u);
   img->array_layers = MAX2(pCreateInfo->arrayLayers, 1u);
   img->bo_offset = 0;
   /* Match fd5_layout.c: pitchalign = cpp_shift + 6 (64B..1024B for 1B..16B blocks). */
   uint32_t cpp_shift = util_logbase2(blocksize);
   uint32_t palign = 1u << (cpp_shift + 6u);
   img->pitchalign = cpp_shift;
   img->pitch = align(nblocksx * blocksize, palign);
   img->array_pitch = align(img->pitch * nblocksy, 64u);
   img->size = align((uint64_t) img->array_pitch * img->array_layers *
                     (img->mip_levels > 1 ? 2u : 1u), 4096u);

#if DETECT_OS_ANDROID
   if (vk_image_is_android_native_buffer(&img->vk)) {
      VkImageDrmFormatModifierExplicitCreateInfoEXT eci = {};
      VkSubresourceLayout plane_layouts[1] = {};
      VkResult res = vk_android_get_anb_layout(pCreateInfo, &eci, plane_layouts, 1);
      if (res != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return res;
      }
      if (eci.drmFormatModifier != DRM_FORMAT_MOD_LINEAR &&
          eci.drmFormatModifier != DRM_FORMAT_MOD_INVALID) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
      if (plane_layouts[0].rowPitch == 0 || (plane_layouts[0].rowPitch & 0x3fu) != 0) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
      img->pitch = (uint32_t) plane_layouts[0].rowPitch;
      img->bo_offset = plane_layouts[0].offset;
      img->array_pitch = align(img->pitch * nblocksy, 64u);
      img->size = align(img->bo_offset + img->array_pitch, 4096u);
      uint32_t tz = (uint32_t) __builtin_ctz(img->pitch);
      img->pitchalign = tz >= 6u ? (MIN2(tz, 8u) - 6u) : 0u;

      res = vk_android_import_anb(&dev->vk, pCreateInfo, pAllocator, &img->vk);
      if (res != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return res;
      }
   }
#endif

   *pImage = tu5_image_to_handle(img);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyImage(VkDevice _device,
                 VkImage _image,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   VK_FROM_HANDLE(tu5_image, img, _image);
   if (!img)
      return;
   vk_image_destroy(&dev->vk, pAllocator, &img->vk);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageMemoryRequirements(VkDevice _device,
                               VkImage _image,
                               VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(tu5_image, img, _image);
   pMemoryRequirements->size = img->size;
   pMemoryRequirements->alignment = 4096;
   pMemoryRequirements->memoryTypeBits = 1;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageMemoryRequirements2(VkDevice _device,
                                const VkImageMemoryRequirementsInfo2 *pInfo,
                                VkMemoryRequirements2 *pMemoryRequirements)
{
   tu5_GetImageMemoryRequirements(_device, pInfo->image,
                                  &pMemoryRequirements->memoryRequirements);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_BindImageMemory2(VkDevice _device,
                     uint32_t bindInfoCount,
                     const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(tu5_image, img, pBindInfos[i].image);
      VK_FROM_HANDLE(tu_device_memory, mem, pBindInfos[i].memory);
      img->bo = mem->bo;
      img->iova = mem->bo->iova + pBindInfos[i].memoryOffset + img->bo_offset;
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageSubresourceLayout(VkDevice _device,
                              VkImage _image,
                              const VkImageSubresource *pSubresource,
                              VkSubresourceLayout *pLayout)
{
   VK_FROM_HANDLE(tu5_image, img, _image);
   memset(pLayout, 0, sizeof(*pLayout));
   pLayout->offset = img->bo_offset;
   pLayout->size = img->size;
   pLayout->rowPitch = img->pitch;
   pLayout->arrayPitch = img->array_pitch;
   pLayout->depthPitch = img->array_pitch;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateImageView(VkDevice _device,
                    const VkImageViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkImageView *pView)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_image_view *view = (struct tu5_image_view *)
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*view), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&dev->vk, &view->base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view->image = tu5_image_from_handle(pCreateInfo->image);
   view->format = pCreateInfo->format;
   view->swiz[0] = tu5_vk_to_swiz(pCreateInfo->components.r, TU5_SWIZ_X);
   view->swiz[1] = tu5_vk_to_swiz(pCreateInfo->components.g, TU5_SWIZ_Y);
   view->swiz[2] = tu5_vk_to_swiz(pCreateInfo->components.b, TU5_SWIZ_Z);
   view->swiz[3] = tu5_vk_to_swiz(pCreateInfo->components.a, TU5_SWIZ_W);
   *pView = (VkImageView) (uintptr_t) view;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyImageView(VkDevice _device,
                     VkImageView _view,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_image_view *view = (struct tu5_image_view *) (uintptr_t) _view;
   if (!view)
      return;
   vk_object_base_finish(&view->base);
   vk_free2(&dev->vk.alloc, pAllocator, view);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateSampler(VkDevice _device,
                  const VkSamplerCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkSampler *pSampler)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_sampler *samp = (struct tu5_sampler *)
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*samp), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!samp)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&dev->vk, &samp->base, VK_OBJECT_TYPE_SAMPLER);
   samp->desc = (struct tu5_sampler_desc) {
      .min_filter = pCreateInfo->minFilter == VK_FILTER_LINEAR ?
         TU5_FILTER_LINEAR : TU5_FILTER_NEAREST,
      .mag_filter = pCreateInfo->magFilter == VK_FILTER_LINEAR ?
         TU5_FILTER_LINEAR : TU5_FILTER_NEAREST,
      .mip_linear = (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR),
      .wrap_s = tu5_vk_to_wrap(pCreateInfo->addressModeU),
      .wrap_t = tu5_vk_to_wrap(pCreateInfo->addressModeV),
      .wrap_r = tu5_vk_to_wrap(pCreateInfo->addressModeW),
      .lod_bias = pCreateInfo->mipLodBias,
      .min_lod = pCreateInfo->minLod,
      .max_lod = pCreateInfo->maxLod,
      .unnormalized_coords = pCreateInfo->unnormalizedCoordinates != VK_FALSE,
      .compare_enable = pCreateInfo->compareEnable != VK_FALSE,
      .compare_op = tu5_vk_to_cmp(pCreateInfo->compareOp),
      .aniso_enable = pCreateInfo->anisotropyEnable != VK_FALSE,
      .max_anisotropy = pCreateInfo->maxAnisotropy,
   };
   *pSampler = (VkSampler) (uintptr_t) samp;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroySampler(VkDevice _device,
                   VkSampler _sampler,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_sampler *samp = (struct tu5_sampler *) (uintptr_t) _sampler;
   if (!samp)
      return;
   vk_object_base_finish(&samp->base);
   vk_free2(&dev->vk.alloc, pAllocator, samp);
}

/* ---- RenderPass & Framebuffer ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateRenderPass2(VkDevice _device,
                      const VkRenderPassCreateInfo2 *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkRenderPass *pRenderPass)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_render_pass *pass = (struct tu5_render_pass *)
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*pass), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pass)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&dev->vk, &pass->base, VK_OBJECT_TYPE_RENDER_PASS);
   pass->attachment_count = MIN2(pCreateInfo->attachmentCount, 16u);
   pass->color_att_count = 0;
   for (uint32_t i = 0; i < 8; i++)
      pass->color_att_indices[i] = VK_ATTACHMENT_UNUSED;
   pass->ds_att_idx = VK_ATTACHMENT_UNUSED;
   for (uint32_t i = 0; i < pass->attachment_count; i++) {
      pass->formats[i] = pCreateInfo->pAttachments[i].format;
      pass->load_ops[i] = pCreateInfo->pAttachments[i].loadOp;
      pass->stencil_load_ops[i] = pCreateInfo->pAttachments[i].stencilLoadOp;
   }
   if (pCreateInfo->subpassCount > 0 && pCreateInfo->pSubpasses) {
      const VkSubpassDescription2 *sp = &pCreateInfo->pSubpasses[0];
      pass->color_att_count = MIN2(sp->colorAttachmentCount, 8u);
      for (uint32_t i = 0; i < pass->color_att_count; i++)
         pass->color_att_indices[i] = sp->pColorAttachments ? sp->pColorAttachments[i].attachment : VK_ATTACHMENT_UNUSED;
      if (sp->pDepthStencilAttachment)
         pass->ds_att_idx = sp->pDepthStencilAttachment->attachment;
   }
   *pRenderPass = (VkRenderPass) (uintptr_t) pass;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyRenderPass(VkDevice _device,
                      VkRenderPass _renderPass,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_render_pass *pass = (struct tu5_render_pass *) (uintptr_t) _renderPass;
   if (!pass)
      return;
   vk_object_base_finish(&pass->base);
   vk_free2(&dev->vk.alloc, pAllocator, pass);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateFramebuffer(VkDevice _device,
                      const VkFramebufferCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_framebuffer *fb = (struct tu5_framebuffer *)
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*fb), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!fb)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&dev->vk, &fb->base, VK_OBJECT_TYPE_FRAMEBUFFER);
   fb->width = pCreateInfo->width;
   fb->height = pCreateInfo->height;
   fb->attachment_count = MIN2(pCreateInfo->attachmentCount, 16u);
   for (uint32_t i = 0; i < fb->attachment_count; i++)
      fb->attachments[i] = (struct tu5_image_view *) (uintptr_t) pCreateInfo->pAttachments[i];

   *pFramebuffer = (VkFramebuffer) (uintptr_t) fb;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyFramebuffer(VkDevice _device,
                       VkFramebuffer _framebuffer,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_framebuffer *fb = (struct tu5_framebuffer *) (uintptr_t) _framebuffer;
   if (!fb)
      return;
   vk_object_base_finish(&fb->base);
   vk_free2(&dev->vk.alloc, pAllocator, fb);
}

/* ---- Descriptor updates ---- */

static VKAPI_ATTR void VKAPI_CALL
tu5_UpdateDescriptorSets(VkDevice _device,
                         uint32_t descriptorWriteCount,
                         const VkWriteDescriptorSet *pDescriptorWrites,
                         uint32_t descriptorCopyCount,
                         const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(tu_descriptor_set, set, write->dstSet);
      if (!set || !set->layout)
         continue;

      const struct tu_descriptor_set_binding_layout *binding =
         &set->layout->binding[write->dstBinding];

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            const VkDescriptorBufferInfo *info = &write->pBufferInfo[j];
            VK_FROM_HANDLE(tu_buffer, buf, info->buffer);
            uint32_t elem = write->dstArrayElement + j;
            uint32_t byte_off = binding->offset + elem * binding->size;
            struct tu5_desc_slot *dst =
               (struct tu5_desc_slot *) ((uint8_t *) set->mapped_ptr + byte_off);
            if (buf) {
               uint64_t size = info->range == VK_WHOLE_SIZE ?
                  (buf->vk.size - info->offset) : info->range;
               uint64_t bo_off = buf->bo ? (buf->iova - buf->bo->iova) + info->offset : 0;
               *dst = (struct tu5_desc_slot) {
                  .iova = buf->iova + info->offset,
                  .size = size,
                  .bo_or_view = buf->bo,
                  .sampler = NULL,
                  .bo_offset = bo_off,
                  .type = (uint32_t) write->descriptorType,
                  .valid = 1,
               };
            } else {
               memset(dst, 0, sizeof(*dst));
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_SAMPLER: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            const VkDescriptorImageInfo *info = &write->pImageInfo[j];
            uint32_t elem = write->dstArrayElement + j;
            uint32_t byte_off = binding->offset + elem * binding->size;
            struct tu5_desc_slot *dst =
               (struct tu5_desc_slot *) ((uint8_t *) set->mapped_ptr + byte_off);
            *dst = (struct tu5_desc_slot) {
               .iova = 0,
               .size = 0,
               .bo_or_view = (write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) ?
                  NULL : (void *) (uintptr_t) info->imageView,
               .sampler = (write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ?
                  NULL : (void *) (uintptr_t) info->sampler,
               .bo_offset = 0,
               .type = (uint32_t) write->descriptorType,
               .valid = 1,
            };
         }
         break;
      }
      default:
         mesa_logw("tu5: ignoring unsupported descriptor type %d", write->descriptorType);
         break;
      }
   }

   if (descriptorCopyCount > 0)
      mesa_logw("tu5: descriptor copies not yet implemented");
}

/* ---- Unified NIR descriptor + push constant + texture lowering ---- */

static uint32_t
tu5_get_or_add_ref(struct tu5_binding_ref *arr, uint32_t *cnt, uint32_t max_cnt,
                   uint32_t set, uint32_t binding)
{
   for (uint32_t i = 0; i < *cnt; i++) {
      if (arr[i].set == set && arr[i].binding == binding)
         return i;
   }
   assert(*cnt < max_cnt);
   uint32_t idx = (*cnt)++;
   arr[idx] = { .set = set, .binding = binding };
   return idx;
}

static bool
tu5_lower_desc_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct tu5_stage_maps *maps = (struct tu5_stage_maps *) data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant: {
      uint32_t base = nir_intrinsic_base(intr);
      uint32_t range = nir_intrinsic_range(intr);
      uint32_t end_bytes = base + MAX2(range, intr->num_components * (intr->def.bit_size / 8u));
      uint32_t vec4s = DIV_ROUND_UP(end_bytes, 16u);
      vec4s = MIN2(vec4s, (uint32_t) (MAX_PUSH_CONSTANTS_SIZE / 16u));
      maps->pc_vec4s = MAX2(maps->pc_vec4s, vec4s);

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *off_dw = nir_ushr_imm(b, intr->src[0].ssa, 2);
      nir_def *load = nir_load_const_ir3(b, intr->num_components,
                                         intr->def.bit_size,
                                         off_dw, .base = base / 4u);
      nir_def_replace(&intr->def, load);
      return true;
   }
   case nir_intrinsic_vulkan_resource_index: {
      VkDescriptorType desc_type = (VkDescriptorType) nir_intrinsic_desc_type(intr);
      uint32_t set = nir_intrinsic_desc_set(intr);
      uint32_t binding = nir_intrinsic_binding(intr);
      uint32_t slot = 0;
      bool handled = false;
      if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          desc_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
         slot = tu5_get_or_add_ref(maps->ssbo_map, &maps->ssbo_count,
                                   TU5_MAX_SSBOS, set, binding);
         handled = true;
      } else if (desc_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                 desc_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
         slot = tu5_get_or_add_ref(maps->ubo_map, &maps->ubo_count,
                                   TU5_MAX_UBOS, set, binding);
         handled = true;
      }
      if (handled) {
         b->cursor = nir_before_instr(&intr->instr);
         nir_def *idx = nir_imm_int(b, slot);
         if (intr->def.num_components == 2)
            idx = nir_vec2(b, idx, nir_imm_int(b, 0));
         nir_def_rewrite_uses(&intr->def, idx);
         nir_instr_remove(&intr->instr);
         return true;
      }
      return false;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *src = intr->src[0].ssa;
      nir_def_rewrite_uses(&intr->def, src);
      nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *base = intr->src[0].ssa;
      nir_def *off = intr->src[1].ssa;
      nir_def *res = nir_iadd(b, base, off);
      nir_def_rewrite_uses(&intr->def, res);
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

static void
tu5_lower_tex_derefs(nir_shader *nir, struct tu5_stage_maps *maps)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);

            int t_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
            if (t_idx >= 0) {
               nir_deref_instr *deref = nir_src_as_deref(tex->src[t_idx].src);
               nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
               if (var) {
                  uint32_t slot = tu5_get_or_add_ref(
                     maps->tex_map, &maps->tex_count, TU5_MAX_TEXTURES,
                     var->data.descriptor_set, var->data.binding);
                  tex->texture_index = slot;
                  BITSET_SET(nir->info.textures_used, slot);
               }
            }

            int s_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
            if (s_idx >= 0) {
               nir_deref_instr *deref = nir_src_as_deref(tex->src[s_idx].src);
               nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
               if (var) {
                  uint32_t slot = tu5_get_or_add_ref(
                     maps->samp_map, &maps->samp_count, TU5_MAX_SAMPLERS,
                     var->data.descriptor_set, var->data.binding);
                  tex->sampler_index = slot;
                  BITSET_SET(nir->info.samplers_used, slot);
               }
            }

            /* Remove deref sources (re-query index after first removal). */
            t_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
            if (t_idx >= 0)
               nir_tex_instr_remove_src(tex, t_idx);
            s_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
            if (s_idx >= 0)
               nir_tex_instr_remove_src(tex, s_idx);
         }
      }
   }
}

static void
tu5_lower_vulkan_descriptors(nir_shader *nir, struct tu5_stage_maps *maps)
{
   memset(maps, 0, sizeof(*maps));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   nir_shader_intrinsics_pass(nir, tu5_lower_desc_instr,
                              nir_metadata_control_flow, maps);
   tu5_lower_tex_derefs(nir, maps);

   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
      uint32_t slot = tu5_get_or_add_ref(maps->ssbo_map, &maps->ssbo_count,
                                         TU5_MAX_SSBOS,
                                         var->data.descriptor_set,
                                         var->data.binding);
      var->data.location = slot;
      var->data.driver_location = slot;
   }
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo) {
      uint32_t slot = tu5_get_or_add_ref(maps->ubo_map, &maps->ubo_count,
                                         TU5_MAX_UBOS,
                                         var->data.descriptor_set,
                                         var->data.binding);
      var->data.location = slot;
      var->data.driver_location = slot;
   }
   nir->info.num_ssbos = maps->ssbo_count;
   nir->info.num_ubos = maps->ubo_count;

   NIR_PASS(_, nir, nir_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* ---- Runtime descriptor/constant resolution helper ---- */

static const struct tu5_desc_slot *
tu5_lookup_desc(const struct tu5_cmd_state *st,
                uint32_t set_idx, uint32_t bnd_idx,
                uint32_t *out_dyn_off)
{
   if (out_dyn_off)
      *out_dyn_off = 0;
   struct tu_descriptor_set *set = set_idx < MAX_SETS ? st->sets[set_idx] : NULL;
   if (!set || !set->layout || bnd_idx >= set->layout->binding_count)
      return NULL;
   const struct tu_descriptor_set_binding_layout *binding =
      &set->layout->binding[bnd_idx];
   const struct tu5_desc_slot *slot =
      (const struct tu5_desc_slot *) ((const uint8_t *) set->mapped_ptr +
                                      binding->offset);
   if (out_dyn_off &&
       (binding->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
        binding->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
      uint32_t d = binding->dynamic_offset_offset / 16;
      if (d < ARRAY_SIZE(st->dynamic_offsets[0]))
         *out_dyn_off = st->dynamic_offsets[set_idx][d];
   }
   return slot->valid ? slot : NULL;
}

struct tu5_stage_res_storage {
   struct tu5_ssbo_desc ssbos[TU5_MAX_SSBOS];
   struct tu5_tex_desc texs[TU5_MAX_TEXTURES];
   struct tu5_sampler_desc samps[TU5_MAX_SAMPLERS];
   uint32_t consts[TU5_MAX_GFX_CONST_DWORDS];
   struct tu5_stage_resources res;
};

static void
tu5_build_stage_resources(struct tu_device *dev,
                          const struct tu5_cmd_state *st,
                          const struct ir3_shader_variant *v,
                          const void *shader_map,
                          const struct tu5_stage_maps *maps,
                          struct tu5_stage_res_storage *out)
{
   memset(out, 0, sizeof(*out));
   const struct ir3_const_state *const_state = ir3_const_state(v);
   uint32_t const_dwords = 0;

   /* 1. Immediates & constant data */
   tu5_extract_consts(v, shader_map, out->consts, ARRAY_SIZE(out->consts),
                      &const_dwords);

   /* 2. Push constants at c[0 .. pc_vec4s-1] */
   if (maps->pc_vec4s > 0) {
      uint32_t copy_dwords = MIN2(maps->pc_vec4s * 4u, (uint32_t) ARRAY_SIZE(out->consts));
      copy_dwords = MIN2(copy_dwords, (uint32_t) (MAX_PUSH_CONSTANTS_SIZE / 4u));
      memcpy(out->consts, st->push_constants, copy_dwords * sizeof(uint32_t));
      const_dwords = MAX2(const_dwords, copy_dwords);
   }

   /* 3. Pushed UBO ranges (ir3_nir_analyze_ubo_ranges) */
   const struct ir3_ubo_analysis_state *ubo_st = &const_state->ubo_state;
   for (uint32_t r = 0; r < ubo_st->num_enabled; r++) {
      const struct ir3_ubo_range *rng = &ubo_st->range[r];
      if (rng->ubo.bindless)
         continue;
      uint32_t ubo_idx = rng->ubo.block;
      if (ubo_idx >= maps->ubo_count)
         continue;
      uint32_t dyn_off = 0;
      const struct tu5_desc_slot *desc =
         tu5_lookup_desc(st, maps->ubo_map[ubo_idx].set,
                         maps->ubo_map[ubo_idx].binding, &dyn_off);
      if (!desc || !desc->bo_or_view)
         continue;
      struct tu_bo *bo = (struct tu_bo *) desc->bo_or_view;
      if (!bo->map)
         tu_bo_map(dev, bo, NULL);
      if (!bo->map)
         continue;
      uint32_t dst_dw = rng->offset / 4u;
      uint32_t size = rng->end > rng->start ? (rng->end - rng->start) : 0;
      uint32_t size_dw = DIV_ROUND_UP(size, 4u);
      if (size > 0 && dst_dw + size_dw <= ARRAY_SIZE(out->consts) &&
          rng->start + dyn_off < desc->size) {
         uint32_t avail = (uint32_t) MIN2((uint64_t) size, desc->size - (rng->start + dyn_off));
         memcpy(out->consts + dst_dw,
                (const uint8_t *) bo->map + desc->bo_offset + dyn_off + rng->start,
                avail);
         const_dwords = MAX2(const_dwords, dst_dw + DIV_ROUND_UP(avail, 4u));
      }
   }

   /* 4. Indirect UBO 64-bit pointers (const_state->offsets.ubo) */
   if (const_state->offsets.ubo != ~0u && v->constlen > const_state->offsets.ubo) {
      uint32_t base_dw = const_state->offsets.ubo * 4u;
      for (uint32_t u = 0; u < maps->ubo_count; u++) {
         uint32_t dyn_off = 0;
         const struct tu5_desc_slot *desc =
            tu5_lookup_desc(st, maps->ubo_map[u].set,
                            maps->ubo_map[u].binding, &dyn_off);
         uint64_t addr = desc ? (desc->iova + dyn_off) : 0;
         if (base_dw + u * 2u + 2u <= ARRAY_SIZE(out->consts)) {
            out->consts[base_dw + u * 2u] = (uint32_t) (addr & 0xffffffffu);
            out->consts[base_dw + u * 2u + 1u] = (uint32_t) (addr >> 32);
            const_dwords = MAX2(const_dwords, base_dw + u * 2u + 2u);
         }
      }
   }

   /* 5. SSBOs */
   for (uint32_t i = 0; i < maps->ssbo_count; i++) {
      uint32_t dyn_off = 0;
      const struct tu5_desc_slot *desc =
         tu5_lookup_desc(st, maps->ssbo_map[i].set,
                         maps->ssbo_map[i].binding, &dyn_off);
      if (desc) {
         out->ssbos[i].iova = desc->iova + dyn_off;
         out->ssbos[i].size = (uint32_t) MIN2(desc->size > dyn_off ? desc->size - dyn_off : 0, UINT32_MAX);
      }
   }

   /* 6. Textures */
   for (uint32_t i = 0; i < maps->tex_count; i++) {
      const struct tu5_desc_slot *desc =
         tu5_lookup_desc(st, maps->tex_map[i].set,
                         maps->tex_map[i].binding, NULL);
      if (desc && desc->bo_or_view) {
         const struct tu5_image_view *view = (const struct tu5_image_view *) desc->bo_or_view;
         const struct tu5_image *img = view->image;
         if (img && img->bo) {
            out->texs[i] = (struct tu5_tex_desc) {
               .iova = img->iova,
               .width = img->extent.width,
               .height = img->extent.height,
               .depth = img->extent.depth ? img->extent.depth : 1,
               .pitch = img->pitch,
               .array_pitch = img->array_pitch,
               .pitchalign = img->pitchalign,
               .fmt = img->pipe_fmt,
               .swiz = { view->swiz[0], view->swiz[1], view->swiz[2], view->swiz[3] },
               .miplevels = 1,
               .valid = true,
            };
         }
      }
   }

   /* 7. Samplers */
   for (uint32_t i = 0; i < maps->samp_count; i++) {
      const struct tu5_desc_slot *desc =
         tu5_lookup_desc(st, maps->samp_map[i].set,
                         maps->samp_map[i].binding, NULL);
      if (desc && desc->sampler) {
         const struct tu5_sampler *samp = (const struct tu5_sampler *) desc->sampler;
         out->samps[i] = samp->desc;
      } else {
         out->samps[i] = (struct tu5_sampler_desc) {
            .min_filter = TU5_FILTER_NEAREST,
            .mag_filter = TU5_FILTER_NEAREST,
            .wrap_s = TU5_WRAP_CLAMP_TO_EDGE,
            .wrap_t = TU5_WRAP_CLAMP_TO_EDGE,
            .wrap_r = TU5_WRAP_CLAMP_TO_EDGE,
         };
      }
   }

   out->res = (struct tu5_stage_resources) {
      .texs = out->texs,
      .tex_cnt = maps->tex_count,
      .samps = out->samps,
      .samp_cnt = maps->samp_count,
      .ssbos = out->ssbos,
      .ssbo_cnt = maps->ssbo_count,
      .consts = out->consts,
      .const_dwords = const_dwords,
   };
}

/* ---- Compute pipeline ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateComputePipelines(VkDevice _device,
                           VkPipelineCache _pipelineCache,
                           uint32_t count,
                           const VkComputePipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
      pPipelines[i] = VK_NULL_HANDLE;

      struct tu_pipeline *pipeline = (struct tu_pipeline *)
         vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*pipeline), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      vk_object_base_init(&dev->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);
      pipeline->type = TU_PIPELINE_COMPUTE;
      pipeline->active_stages = VK_SHADER_STAGE_COMPUTE_BIT;

      struct tu5_compute_pipeline *priv = (struct tu5_compute_pipeline *)
         vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*priv), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!priv) {
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      pipeline->a5xx_priv = priv;

      void *mem_ctx = ralloc_context(NULL);
      const struct spirv_to_nir_options spirv_options = {
         .ubo_addr_format = nir_address_format_32bit_index_offset,
         .ssbo_addr_format = nir_address_format_32bit_index_offset,
         .phys_ssbo_addr_format = nir_address_format_64bit_global,
         .push_const_addr_format = nir_address_format_logical,
         .shared_addr_format = nir_address_format_32bit_offset,
         .global_addr_format = nir_address_format_64bit_global,
      };
      nir_shader *nir = NULL;
      VkResult sr = vk_pipeline_shader_stage_to_nir(
         &dev->vk, vk_compute_pipeline_create_flags(ci), &ci->stage,
         &spirv_options, ir3_get_compiler_options(dev->compiler),
         mem_ctx, &nir);
      if (sr != VK_SUCCESS || !nir) {
         ralloc_free(mem_ctx);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = sr != VK_SUCCESS ? sr : vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         break;
      }

      NIR_PASS(_, nir, nir_lower_system_values);
      nir_lower_compute_system_values_options csv_opts = {
         .has_base_workgroup_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      tu5_lower_vulkan_descriptors(nir, &priv->maps);

      struct ir3_shader_options shader_opts = {
         .num_reserved_user_consts = priv->maps.pc_vec4s,
         .api_wavesize = IR3_SINGLE_OR_DOUBLE,
         .real_wavesize = IR3_SINGLE_OR_DOUBLE,
      };
      ir3_finalize_nir(dev->compiler, &shader_opts.nir_options, nir);

      ralloc_steal(NULL, nir);
      ralloc_free(mem_ctx);

      priv->shader = ir3_shader_from_nir(dev->compiler, nir, &shader_opts, NULL);
      if (!priv->shader) {
         ralloc_free(nir);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      ir3_nir_post_finalize(priv->shader);

      struct ir3_shader_key key = {};
      priv->variant = ir3_shader_create_variant(priv->shader, &key, false);
      if (!priv->variant) {
         ir3_shader_destroy(priv->shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         break;
      }

      VkResult br = tu5_upload_shader_bo(dev, &pipeline->base, priv->variant,
                                         "tu5_cs_shader", &priv->shader_bo);
      if (br != VK_SUCCESS) {
         ir3_shader_destroy(priv->shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = br;
         break;
      }

      const struct ir3_shader_variant *v = priv->variant;
      priv->prog = (struct tu5_cs_prog_info) {
         .shader_iova = priv->shader_bo->iova,
         .instrlen = v->instrlen,
         .constlen = v->constlen,
         .max_reg = v->info.max_reg,
         .max_half_reg = v->info.max_half_reg,
         .branchstack_hw = ir3_shader_branchstack_hw(v),
         .double_threadsize = v->info.double_threadsize,
         .has_ssbo = v->has_ssbo || (priv->maps.ssbo_count > 0),
         .local_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID),
         .wg_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID),
         .local_size = {
            nir->info.workgroup_size[0] ? nir->info.workgroup_size[0] : 1,
            nir->info.workgroup_size[1] ? nir->info.workgroup_size[1] : 1,
            nir->info.workgroup_size[2] ? nir->info.workgroup_size[2] : 1,
         },
         .pvtmem_size = v->pvtmem_size,
      };

      pPipelines[i] = tu_pipeline_to_handle(pipeline);
   }

   return result;
}

/* ---- Graphics pipeline (VS + FS, sysmem) ---- */

static struct ir3_shader *
tu5_compile_gfx_stage(struct tu_device *dev,
                      VkPipelineCreateFlags2KHR flags,
                      const VkPipelineShaderStageCreateInfo *stage_info,
                      struct tu5_stage_maps *out_maps,
                      struct ir3_shader_variant **out_variant)
{
   void *mem_ctx = ralloc_context(NULL);
   const struct spirv_to_nir_options spirv_options = {
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
   };
   nir_shader *nir = NULL;
   VkResult sr = vk_pipeline_shader_stage_to_nir(
      &dev->vk, flags, stage_info, &spirv_options,
      ir3_get_compiler_options(dev->compiler), mem_ctx, &nir);
   if (sr != VK_SUCCESS || !nir) {
      ralloc_free(mem_ctx);
      return NULL;
   }

   NIR_PASS(_, nir, nir_lower_system_values);
   tu5_lower_vulkan_descriptors(nir, out_maps);
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs,
                               nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs,
                               nir->info.stage);
   ir3_nir_lower_io_to_temporaries(nir);

   struct ir3_shader_options shader_opts = {
      .num_reserved_user_consts = out_maps->pc_vec4s,
      .api_wavesize = IR3_SINGLE_OR_DOUBLE,
      .real_wavesize = IR3_SINGLE_OR_DOUBLE,
   };
   ir3_finalize_nir(dev->compiler, &shader_opts.nir_options, nir);

   ralloc_steal(NULL, nir);
   ralloc_free(mem_ctx);

   struct ir3_shader *shader =
      ir3_shader_from_nir(dev->compiler, nir, &shader_opts, NULL);
   if (!shader) {
      ralloc_free(nir);
      return NULL;
   }
   ir3_nir_post_finalize(shader);

   struct ir3_shader_key key = {};
   struct ir3_shader_variant *v = ir3_shader_create_variant(shader, &key, false);
   if (!v) {
      ir3_shader_destroy(shader);
      return NULL;
   }
   *out_variant = v;
   return shader;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateGraphicsPipelines(VkDevice _device,
                            VkPipelineCache _pipelineCache,
                            uint32_t count,
                            const VkGraphicsPipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];
      pPipelines[i] = VK_NULL_HANDLE;

      const VkPipelineShaderStageCreateInfo *vs_ci = NULL;
      const VkPipelineShaderStageCreateInfo *fs_ci = NULL;
      for (uint32_t s = 0; s < ci->stageCount; s++) {
         if (ci->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs_ci = &ci->pStages[s];
         else if (ci->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs_ci = &ci->pStages[s];
      }
      if (!vs_ci || !fs_ci) {
         result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         break;
      }

      struct tu_pipeline *pipeline = (struct tu_pipeline *)
         vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*pipeline), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      vk_object_base_init(&dev->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);
      pipeline->type = TU_PIPELINE_GRAPHICS;
      pipeline->active_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

      struct tu5_gfx_pipeline *priv = (struct tu5_gfx_pipeline *)
         vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*priv), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!priv) {
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      pipeline->a5xx_priv = priv;

      VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
      priv->vs_shader = tu5_compile_gfx_stage(dev, flags, vs_ci, &priv->vs_maps, &priv->vs);
      priv->fs_shader = tu5_compile_gfx_stage(dev, flags, fs_ci, &priv->fs_maps, &priv->fs);
      if (!priv->vs_shader || !priv->fs_shader) {
         if (priv->vs_shader) ir3_shader_destroy(priv->vs_shader);
         if (priv->fs_shader) ir3_shader_destroy(priv->fs_shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         break;
      }

      VkResult br = tu5_upload_shader_bo(dev, &pipeline->base, priv->vs,
                                         "tu5_vs_shader", &priv->vs_bo);
      if (br == VK_SUCCESS)
         br = tu5_upload_shader_bo(dev, &pipeline->base, priv->fs,
                                   "tu5_fs_shader", &priv->fs_bo);
      if (br != VK_SUCCESS) {
         if (priv->vs_bo) tu_bo_finish(dev, priv->vs_bo);
         if (priv->fs_bo) tu_bo_finish(dev, priv->fs_bo);
         ir3_shader_destroy(priv->vs_shader);
         ir3_shader_destroy(priv->fs_shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
         vk_object_base_finish(&pipeline->base);
         vk_free2(&dev->vk.alloc, pAllocator, pipeline);
         result = br;
         break;
      }

      /* Link VS -> FS matching fd5_program.c (append POS/PSIZ at end). */
      struct ir3_shader_linkage l = {};
      ir3_link_shaders(&l, priv->vs, priv->fs, true);
      uint32_t pos_regid = ir3_find_output_regid(priv->vs, VARYING_SLOT_POS);
      uint32_t psize_regid = ir3_find_output_regid(priv->vs, VARYING_SLOT_PSIZ);
      uint32_t psize_loc = 0xff;
      uint32_t varmask[4] = { l.varmask[0], l.varmask[1], l.varmask[2], l.varmask[3] };
      if (VALIDREG(pos_regid))
         ir3_link_add(&l, VARYING_SLOT_POS, pos_regid, 0xf, l.max_loc);
      if (VALIDREG(psize_regid)) {
         psize_loc = l.max_loc;
         ir3_link_add(&l, VARYING_SLOT_PSIZ, psize_regid, 0x1, l.max_loc);
      }

      struct tu5_gfx_prog_info *p = &priv->prog;
      memset(p, 0, sizeof(*p));
      p->vs_iova = priv->vs_bo->iova;
      p->vs_instrlen = priv->vs->instrlen;
      p->vs_constlen = priv->vs->constlen;
      p->vs_max_reg = priv->vs->info.max_reg;
      p->vs_max_half_reg = priv->vs->info.max_half_reg;
      p->vs_branchstack_hw = ir3_shader_branchstack_hw(priv->vs);
      p->vs_double_threadsize = priv->vs->info.double_threadsize;
      p->vs_writes_psize = priv->vs->writes_psize;
      p->vs_has_ssbo = priv->vs->has_ssbo || (priv->vs_maps.ssbo_count > 0);
      p->vtx_id_regid = ir3_find_sysval_regid(priv->vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
      p->inst_id_regid = ir3_find_sysval_regid(priv->vs, SYSTEM_VALUE_INSTANCE_ID);
      p->vs_out_cnt = MIN2(l.cnt, (uint32_t) TU5_MAX_VS_VARS);
      p->vs_max_loc = l.max_loc;
      for (uint32_t v = 0; v < p->vs_out_cnt; v++) {
         p->vs_vars[v].regid = l.var[v].regid;
         p->vs_vars[v].compmask = l.var[v].compmask;
         p->vs_vars[v].loc = l.var[v].loc;
      }
      memcpy(p->varmask, varmask, sizeof(varmask));

      p->fs_iova = priv->fs_bo->iova;
      p->fs_instrlen = priv->fs->instrlen;
      p->fs_constlen = priv->fs->constlen;
      p->fs_max_reg = priv->fs->info.max_reg;
      p->fs_max_half_reg = priv->fs->info.max_half_reg;
      p->fs_branchstack_hw = ir3_shader_branchstack_hw(priv->fs);
      p->fs_double_threadsize = priv->fs->info.double_threadsize;
      p->fs_has_ssbo = priv->fs->has_ssbo || (priv->fs_maps.ssbo_count > 0);
      p->fs_total_in = priv->fs->total_in;
      uint32_t max_rt = 1;
      for (uint32_t r = 0; r < 8; r++) {
         uint32_t cr = priv->fs->color0_mrt ?
            ir3_find_output_regid(priv->fs, FRAG_RESULT_COLOR) :
            ir3_find_output_regid(priv->fs, (gl_frag_result) (FRAG_RESULT_DATA0 + r));
         p->color_regid[r] = cr;
         p->color_half[r] = VALIDREG(cr) && (cr & HALF_REG_ID);
         if (VALIDREG(cr) && r + 1 > max_rt)
            max_rt = r + 1;
      }
      if (ci->renderPass != VK_NULL_HANDLE) {
         const struct tu5_render_pass *rp =
            (const struct tu5_render_pass *) (uintptr_t) ci->renderPass;
         if (rp && rp->color_att_count > max_rt)
            max_rt = rp->color_att_count;
      }
      p->num_rts = MIN2(max_rt, 8u);
      for (uint32_t j = 0; j < 6; j++)
         p->ij_regid[j] = ir3_find_sysval_regid(priv->fs,
            (gl_system_value) (SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + j));
      p->coord_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_FRAG_COORD);
      p->zwcoord_regid = VALIDREG(p->coord_regid) ? (p->coord_regid + 2) : regid(63, 0);
      p->fragcoord_compmask = priv->fs->fragcoord_compmask;
      p->face_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_FRONT_FACE);
      p->samp_id_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_SAMPLE_ID);
      p->samp_mask_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
      p->fs_frag_face = priv->fs->frag_face;
      p->fs_need_pixlod = priv->fs->need_pixlod;
      p->vs_need_pixlod = priv->vs->need_pixlod;
      p->psize_loc = psize_loc;

      /* Populate flat-interpolation bits in VPC_VARYING_INTERP_MODE (fd5_program.c). */
      for (int j = -1;
           (j = ir3_next_varying(priv->fs, j)) < (int) priv->fs->inputs_count;) {
         if (!priv->fs->inputs[j].flat)
            continue;
         unsigned compmask = priv->fs->inputs[j].compmask;
         uint32_t loc = priv->fs->inputs[j].inloc;
         for (int c = 0; c < 4; c++) {
            if (compmask & (1u << c)) {
               p->vinterp[loc / 16] |= 1u << ((loc % 16) * 2);
               loc++;
            }
         }
      }

      /* Rasterizer state */
      p->rast.line_width = 1.0f;
      if (ci->pRasterizationState) {
         const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
         if (rs->cullMode == VK_CULL_MODE_FRONT_AND_BACK)
            p->rast.cull_mode = TU5_CULL_BOTH;
         else if (rs->cullMode & VK_CULL_MODE_FRONT_BIT)
            p->rast.cull_mode = TU5_CULL_FRONT;
         else if (rs->cullMode & VK_CULL_MODE_BACK_BIT)
            p->rast.cull_mode = TU5_CULL_BACK;
         p->rast.front_cw = (rs->frontFace == VK_FRONT_FACE_CLOCKWISE);
         p->rast.poly_mode = tu5_vk_to_poly_mode(rs->polygonMode);
         p->rast.line_width = rs->lineWidth > 0.0f ? rs->lineWidth : 1.0f;
         p->rast.depth_bias_enable = rs->depthBiasEnable != VK_FALSE;
         p->rast.depth_bias_constant = rs->depthBiasConstantFactor;
         p->rast.depth_bias_slope = rs->depthBiasSlopeFactor;
         p->rast.depth_bias_clamp = rs->depthBiasClamp;
      }

      /* Depth state */
      if (ci->pDepthStencilState) {
         const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
         p->zsa.depth_test = ds->depthTestEnable != VK_FALSE;
         p->zsa.depth_write = ds->depthWriteEnable != VK_FALSE;
         p->zsa.depth_op = tu5_vk_to_cmp(ds->depthCompareOp);
      } else {
         p->zsa.depth_op = TU5_CMP_ALWAYS;
      }

      /* Color blend state (up to 8 MRTs, independentBlend, logicOp) */
      for (uint32_t r = 0; r < 8; r++)
         p->blend.mrt[r].write_mask = 0xf;
      p->blend.attachment_count = p->num_rts;
      if (ci->pColorBlendState) {
         const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
         memcpy(p->blend.constants, cb->blendConstants, sizeof(p->blend.constants));
         p->blend.logic_op_enable = cb->logicOpEnable != VK_FALSE;
         p->blend.logic_op = tu5_vk_to_rop(cb->logicOp);
         uint32_t cnt = MIN2(cb->attachmentCount, 8u);
         if (cnt > p->num_rts)
            p->num_rts = cnt;
         p->blend.attachment_count = cnt;
         bool any_diff = false;
         for (uint32_t r = 0; r < cnt && cb->pAttachments; r++) {
            const VkPipelineColorBlendAttachmentState *a = &cb->pAttachments[r];
            p->blend.mrt[r].enable = a->blendEnable != VK_FALSE;
            p->blend.mrt[r].write_mask = (uint8_t) (a->colorWriteMask & 0xf);
            p->blend.mrt[r].src_rgb = tu5_vk_to_bf(a->srcColorBlendFactor);
            p->blend.mrt[r].dst_rgb = tu5_vk_to_bf(a->dstColorBlendFactor);
            p->blend.mrt[r].op_rgb = tu5_vk_to_bo(a->colorBlendOp);
            p->blend.mrt[r].src_alpha = tu5_vk_to_bf(a->srcAlphaBlendFactor);
            p->blend.mrt[r].dst_alpha = tu5_vk_to_bf(a->dstAlphaBlendFactor);
            p->blend.mrt[r].op_alpha = tu5_vk_to_bo(a->alphaBlendOp);
            if (r > 0 && memcmp(&p->blend.mrt[r], &p->blend.mrt[0], sizeof(p->blend.mrt[0])) != 0)
               any_diff = true;
         }
         p->blend.independent_blend = any_diff;
      }

      /* Vertex input mapping */
      if (ci->pVertexInputState) {
         const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
         for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) {
            uint32_t idx = vi->pVertexBindingDescriptions[b].binding;
            if (idx < TU5_MAX_VTX_BUFS)
               priv->binding_strides[idx] = vi->pVertexBindingDescriptions[b].stride;
         }
         for (uint32_t a = 0; a < vi->vertexAttributeDescriptionCount &&
              priv->vtx_attr_cnt < TU5_MAX_VTX_ATTRS; a++) {
            const VkVertexInputAttributeDescription *ad = &vi->pVertexAttributeDescriptions[a];
            enum pipe_format vf = vk_format_to_pipe_format(ad->format);
            struct tu5_hw_fmt_caps vcaps;
            if (!tu5_hw_get_fmt_caps(vf, &vcaps) || !vcaps.has_vtx)
               continue;
            bool is_int = vcaps.is_int;
            uint32_t regid_val = regid(63, 0);
            uint32_t compmask = 0;
            for (uint32_t in_i = 0; in_i < priv->vs->inputs_count; in_i++) {
               if (priv->vs->inputs[in_i].sysval)
                  continue;
               if (priv->vs->inputs[in_i].slot == VERT_ATTRIB_GENERIC0 + ad->location) {
                  regid_val = priv->vs->inputs[in_i].regid;
                  compmask = priv->vs->inputs[in_i].compmask;
                  break;
               }
            }
            if (!compmask)
               continue;
            priv->vtx_attrs[priv->vtx_attr_cnt++] = (struct tu5_vtx_attr_desc) {
               .binding = ad->binding,
               .offset = ad->offset,
               .fmt = vf,
               .regid = regid_val,
               .compmask = compmask,
               .is_int = is_int,
            };
         }
      }

      /* Static viewport / scissor */
      if (ci->pViewportState) {
         if (ci->pViewportState->viewportCount > 0 && ci->pViewportState->pViewports) {
            const VkViewport *v = &ci->pViewportState->pViewports[0];
            priv->has_static_vp = true;
            priv->static_vp.x = v->x;
            priv->static_vp.y = v->y;
            priv->static_vp.width = v->width;
            priv->static_vp.height = v->height;
            priv->static_vp.min_depth = v->minDepth;
            priv->static_vp.max_depth = v->maxDepth;
         }
         if (ci->pViewportState->scissorCount > 0 && ci->pViewportState->pScissors) {
            const VkRect2D *sc = &ci->pViewportState->pScissors[0];
            priv->has_static_sc = true;
            priv->static_vp.sc_x = sc->offset.x;
            priv->static_vp.sc_y = sc->offset.y;
            priv->static_vp.sc_w = sc->extent.width;
            priv->static_vp.sc_h = sc->extent.height;
         }
      }

      priv->prim = ci->pInputAssemblyState ?
         tu5_vk_to_prim(ci->pInputAssemblyState->topology) : TU5_PRIM_TRIANGLE_LIST;
      pPipelines[i] = tu_pipeline_to_handle(pipeline);
   }

   return result;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyPipeline(VkDevice _device,
                    VkPipeline _pipeline,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   VK_FROM_HANDLE(tu_pipeline, pipeline, _pipeline);
   if (!pipeline)
      return;

   if (pipeline->a5xx_priv) {
      if (pipeline->type == TU_PIPELINE_COMPUTE) {
         struct tu5_compute_pipeline *priv =
            (struct tu5_compute_pipeline *) pipeline->a5xx_priv;
         if (priv->shader_bo)
            tu_bo_finish(dev, priv->shader_bo);
         if (priv->shader)
            ir3_shader_destroy(priv->shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
      } else if (pipeline->type == TU_PIPELINE_GRAPHICS) {
         struct tu5_gfx_pipeline *priv =
            (struct tu5_gfx_pipeline *) pipeline->a5xx_priv;
         if (priv->vs_bo)
            tu_bo_finish(dev, priv->vs_bo);
         if (priv->fs_bo)
            tu_bo_finish(dev, priv->fs_bo);
         if (priv->vs_shader)
            ir3_shader_destroy(priv->vs_shader);
         if (priv->fs_shader)
            ir3_shader_destroy(priv->fs_shader);
         vk_free2(&dev->vk.alloc, pAllocator, priv);
      }
      pipeline->a5xx_priv = NULL;
   }

   vk_object_base_finish(&pipeline->base);
   vk_free2(&dev->vk.alloc, pAllocator, pipeline);
}

/* ---- Command buffer entrypoints ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                       const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VkResult result = tu_cmd_buffer_begin(cmd_buffer, pBeginInfo);
   if (result != VK_SUCCESS)
      return result;

   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memset(st, 0, sizeof(*st));

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      result = tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_INIT_DWORDS);
      if (result != VK_SUCCESS)
         return result;
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_init(&w);
      cmd_buffer->cs.cur = w.cur;
   }

   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   tu_cs_end(&cmd_buffer->cs);
   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);
   return vk_command_buffer_end(&cmd_buffer->vk);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindPipeline(VkCommandBuffer commandBuffer,
                    VkPipelineBindPoint pipelineBindPoint,
                    VkPipeline _pipeline)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_pipeline, pipeline, _pipeline);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      st->compute_pipeline = pipeline;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      st->gfx_pipeline = pipeline;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                          VkPipelineBindPoint pipelineBindPoint,
                          VkPipelineLayout _layout,
                          uint32_t firstSet,
                          uint32_t descriptorSetCount,
                          const VkDescriptorSet *pDescriptorSets,
                          uint32_t dynamicOffsetCount,
                          const uint32_t *pDynamicOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;

   uint32_t dyn_idx = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      uint32_t set_idx = firstSet + i;
      if (set_idx >= MAX_SETS)
         continue;
      VK_FROM_HANDLE(tu_descriptor_set, set, pDescriptorSets[i]);
      st->sets[set_idx] = set;
      if (set && set->layout && set->layout->dynamic_offset_size > 0) {
         uint32_t n = set->layout->dynamic_offset_size / 16;
         for (uint32_t d = 0; d < n && dyn_idx < dynamicOffsetCount; d++)
            st->dynamic_offsets[set_idx][d] = pDynamicOffsets[dyn_idx++];
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdPushConstants(VkCommandBuffer commandBuffer,
                     VkPipelineLayout layout,
                     VkShaderStageFlags stageFlags,
                     uint32_t offset,
                     uint32_t size,
                     const void *pValues)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;
   if (offset + size <= MAX_PUSH_CONSTANTS_SIZE)
      memcpy(st->push_constants + offset, pValues, size);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindVertexBuffers(VkCommandBuffer commandBuffer,
                         uint32_t firstBinding,
                         uint32_t bindingCount,
                         const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;
   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t idx = firstBinding + i;
      if (idx >= TU5_MAX_VTX_BUFS)
         continue;
      VK_FROM_HANDLE(tu_buffer, buf, pBuffers[i]);
      st->vtx_bufs[idx] = buf;
      st->vtx_offsets[idx] = pOffsets[i];
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindIndexBuffer(VkCommandBuffer commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset,
                       VkIndexType indexType)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;
   st->idx_buf = buf;
   st->idx_offset = offset;
   st->idx_32bit = (indexType == VK_INDEX_TYPE_UINT32);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetViewport(VkCommandBuffer commandBuffer,
                   uint32_t firstViewport,
                   uint32_t viewportCount,
                   const VkViewport *pViewports)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st || firstViewport != 0 || viewportCount == 0)
      return;
   st->has_dyn_vp = true;
   st->dyn_vp.x = pViewports[0].x;
   st->dyn_vp.y = pViewports[0].y;
   st->dyn_vp.width = pViewports[0].width;
   st->dyn_vp.height = pViewports[0].height;
   st->dyn_vp.min_depth = pViewports[0].minDepth;
   st->dyn_vp.max_depth = pViewports[0].maxDepth;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetScissor(VkCommandBuffer commandBuffer,
                  uint32_t firstScissor,
                  uint32_t scissorCount,
                  const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st || firstScissor != 0 || scissorCount == 0)
      return;
   st->has_dyn_sc = true;
   st->dyn_vp.sc_x = pScissors[0].offset.x;
   st->dyn_vp.sc_y = pScissors[0].offset.y;
   st->dyn_vp.sc_w = pScissors[0].extent.width;
   st->dyn_vp.sc_h = pScissors[0].extent.height;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                        const VkRenderPassBeginInfo *pRenderPassBegin,
                        const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;

   struct tu5_render_pass *rp =
      (struct tu5_render_pass *) (uintptr_t) pRenderPassBegin->renderPass;
   struct tu5_framebuffer *fb =
      (struct tu5_framebuffer *) (uintptr_t) pRenderPassBegin->framebuffer;
   st->in_render_pass = true;
   st->rp = rp;
   st->fb = fb;

   struct tu5_mrt_desc mrts[8] = {};
   uint32_t mrt_cnt = 0;
   struct tu5_zs_desc zs = {};
   const struct tu5_zs_desc *zs_ptr = NULL;

   uint32_t clear_color_mask = 0;
   uint32_t packed_colors[8][4] = {};

   if (rp && fb) {
      mrt_cnt = MIN2(rp->color_att_count, 8u);
      for (uint32_t r = 0; r < mrt_cnt; r++) {
         uint32_t att_idx = rp->color_att_indices[r];
         if (att_idx == VK_ATTACHMENT_UNUSED || att_idx >= fb->attachment_count)
            continue;
         if (!fb->attachments[att_idx] || !fb->attachments[att_idx]->image)
            continue;
         struct tu5_image *img = fb->attachments[att_idx]->image;
         if (img->is_depth || !img->caps.has_rb)
            continue;
         mrts[r] = (struct tu5_mrt_desc) {
            .iova = img->iova,
            .pitch = img->pitch,
            .array_pitch = img->array_pitch,
            .fmt = img->pipe_fmt,
            .valid = true,
         };
         if (att_idx < rp->attachment_count &&
             rp->load_ops[att_idx] == VK_ATTACHMENT_LOAD_OP_CLEAR &&
             att_idx < pRenderPassBegin->clearValueCount &&
             pRenderPassBegin->pClearValues) {
            clear_color_mask |= (1u << r);
            tu5_pack_clear_color(img->pipe_fmt, img->caps.swap,
                                 &pRenderPassBegin->pClearValues[att_idx].color,
                                 packed_colors[r]);
         }
      }
   }

   if (rp && rp->ds_att_idx != VK_ATTACHMENT_UNUSED &&
       fb && rp->ds_att_idx < fb->attachment_count &&
       fb->attachments[rp->ds_att_idx] && fb->attachments[rp->ds_att_idx]->image &&
       fb->attachments[rp->ds_att_idx]->image->is_depth) {
      struct tu5_image *dimg = fb->attachments[rp->ds_att_idx]->image;
      zs = (struct tu5_zs_desc) {
         .iova = dimg->iova,
         .pitch = dimg->pitch,
         .array_pitch = dimg->array_pitch,
         .fmt = dimg->depth_fmt,
      };
      zs_ptr = &zs;
   }

   if (tu_cs_reserve_space(&cmd_buffer->cs,
                           TU5_HW_SYSMEM_BEGIN_DWORDS + TU5_HW_SYSMEM_CLEAR_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_sysmem_begin(&w, fb->width, fb->height, mrts, mrt_cnt, zs_ptr);

   bool clear_depth = false;
   bool clear_stencil = false;
   uint32_t packed_zs = 0;
   if (rp && zs_ptr && rp->ds_att_idx < rp->attachment_count &&
       rp->ds_att_idx < pRenderPassBegin->clearValueCount &&
       pRenderPassBegin->pClearValues) {
      clear_depth = (rp->load_ops[rp->ds_att_idx] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      clear_stencil = (rp->stencil_load_ops[rp->ds_att_idx] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      if (clear_depth || clear_stencil)
         packed_zs = tu5_pack_clear_zs(zs.fmt,
                                       &pRenderPassBegin->pClearValues[rp->ds_att_idx].depthStencil);
   }
   if (clear_color_mask || clear_depth || clear_stencil) {
      tu5_hw_emit_sysmem_clear(&w, clear_color_mask, packed_colors,
                               clear_depth, clear_stencil, packed_zs,
                               global_iova(cmd_buffer, seqno_dummy));
   }

   cmd_buffer->cs.cur = w.cur;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdEndRenderPass2(VkCommandBuffer commandBuffer,
                      const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st)
      return;

   st->in_render_pass = false;
   st->rp = NULL;
   st->fb = NULL;

   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_SYSMEM_END_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_sysmem_end(&w, global_iova(cmd_buffer, seqno_dummy));
   cmd_buffer->cs.cur = w.cur;
}

static void
tu5_emit_draw(struct tu_cmd_buffer *cmd_buffer,
              struct tu5_cmd_state *st,
              const struct tu5_draw_info *draw)
{
   if (!st || !st->in_render_pass || !st->fb ||
       !st->gfx_pipeline || !st->gfx_pipeline->a5xx_priv)
      return;

   struct tu5_gfx_pipeline *priv =
      (struct tu5_gfx_pipeline *) st->gfx_pipeline->a5xx_priv;
   struct tu5_draw_info actual_draw = *draw;
   actual_draw.prim = priv->prim;

   struct tu5_viewport_scissor vp = {
      .x = 0.0f, .y = 0.0f,
      .width = (float) st->fb->width,
      .height = (float) st->fb->height,
      .min_depth = 0.0f, .max_depth = 1.0f,
      .sc_x = 0, .sc_y = 0,
      .sc_w = st->fb->width, .sc_h = st->fb->height,
   };
   if (st->has_dyn_vp) {
      vp.x = st->dyn_vp.x; vp.y = st->dyn_vp.y;
      vp.width = st->dyn_vp.width; vp.height = st->dyn_vp.height;
      vp.min_depth = st->dyn_vp.min_depth; vp.max_depth = st->dyn_vp.max_depth;
   } else if (priv->has_static_vp) {
      vp.x = priv->static_vp.x; vp.y = priv->static_vp.y;
      vp.width = priv->static_vp.width; vp.height = priv->static_vp.height;
      vp.min_depth = priv->static_vp.min_depth; vp.max_depth = priv->static_vp.max_depth;
   }
   if (st->has_dyn_sc) {
      vp.sc_x = st->dyn_vp.sc_x; vp.sc_y = st->dyn_vp.sc_y;
      vp.sc_w = st->dyn_vp.sc_w; vp.sc_h = st->dyn_vp.sc_h;
   } else if (priv->has_static_sc) {
      vp.sc_x = priv->static_vp.sc_x; vp.sc_y = priv->static_vp.sc_y;
      vp.sc_w = priv->static_vp.sc_w; vp.sc_h = priv->static_vp.sc_h;
   }

   struct tu5_vtx_buf_desc vbs[TU5_MAX_VTX_BUFS] = {};
   for (uint32_t i = 0; i < TU5_MAX_VTX_BUFS; i++) {
      if (st->vtx_bufs[i]) {
         vbs[i].iova = st->vtx_bufs[i]->iova + st->vtx_offsets[i];
         vbs[i].size = (uint32_t) (st->vtx_bufs[i]->vk.size - st->vtx_offsets[i]);
         vbs[i].stride = priv->binding_strides[i];
      }
   }

   struct tu5_stage_res_storage vs_res = {};
   struct tu5_stage_res_storage fs_res = {};
   tu5_build_stage_resources(cmd_buffer->device, st, priv->vs,
                             priv->vs_bo->map, &priv->vs_maps, &vs_res);
   tu5_build_stage_resources(cmd_buffer->device, st, priv->fs,
                             priv->fs_bo->map, &priv->fs_maps, &fs_res);

   uint32_t need = tu5_hw_gfx_draw_dwords(priv->vtx_attr_cnt,
                                          &vs_res.res, &fs_res.res);
   if (tu_cs_reserve_space(&cmd_buffer->cs, need) != VK_SUCCESS)
      return;

   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_gfx_draw(&w, &priv->prog, &vp,
                        vbs, TU5_MAX_VTX_BUFS,
                        priv->vtx_attrs, priv->vtx_attr_cnt,
                        &vs_res.res, &fs_res.res, &actual_draw);
   cmd_buffer->cs.cur = w.cur;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDraw(VkCommandBuffer commandBuffer,
            uint32_t vertexCount,
            uint32_t instanceCount,
            uint32_t firstVertex,
            uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   struct tu5_draw_info draw = {
      .prim = TU5_PRIM_TRIANGLE_LIST,
      .count = vertexCount,
      .instance_count = instanceCount,
      .vertex_offset = (int32_t) firstVertex,
      .first_instance = firstInstance,
      .indexed = false,
   };
   tu5_emit_draw(cmd_buffer, st, &draw);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                   uint32_t indexCount,
                   uint32_t instanceCount,
                   uint32_t firstIndex,
                   int32_t vertexOffset,
                   uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st || !st->idx_buf)
      return;
   uint32_t idx_stride = st->idx_32bit ? 4u : 2u;
   uint64_t off = st->idx_offset + (uint64_t) firstIndex * idx_stride;
   uint32_t avail = st->idx_buf->vk.size > off ?
      (uint32_t) ((st->idx_buf->vk.size - off) / idx_stride) : 0;
   struct tu5_draw_info draw = {
      .prim = TU5_PRIM_TRIANGLE_LIST,
      .count = indexCount,
      .instance_count = instanceCount,
      .vertex_offset = vertexOffset,
      .first_instance = firstInstance,
      .indexed = true,
      .index_32bit = st->idx_32bit,
      .index_iova = st->idx_buf->iova + off,
      .max_indices = avail,
   };
   tu5_emit_draw(cmd_buffer, st, &draw);
}

/* ---- Hardware 2D Blit copy commands ---- */

static void
tu5_emit_buf_copy_chunks(struct tu_cmd_buffer *cmd_buffer,
                         uint64_t src_iova,
                         uint64_t dst_iova,
                         uint64_t size)
{
   const uint32_t max_chunk = 0x4000u - 0x40u;
   uint64_t off = 0;
   while (off < size) {
      uint32_t chunk = (uint32_t) MIN2(size - off, (uint64_t) max_chunk);
      if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_OP_DWORDS) != VK_SUCCESS)
         return;
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_blit2d_buf_chunk(&w, src_iova + off, dst_iova + off, chunk);
      cmd_buffer->cs.cur = w.cur;
      off += chunk;
   }
}

static void
tu5_blit2d_begin(struct tu_cmd_buffer *cmd_buffer)
{
   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_SETUP_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_blit2d_setup(&w);
   cmd_buffer->cs.cur = w.cur;
}

static void
tu5_blit2d_end(struct tu_cmd_buffer *cmd_buffer)
{
   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_FINI_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_blit2d_fini(&w, global_iova(cmd_buffer, seqno_dummy));
   cmd_buffer->cs.cur = w.cur;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                   const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, pCopyBufferInfo->dstBuffer);
   if (!src || !dst || !pCopyBufferInfo->regionCount)
      return;

   tu5_blit2d_begin(cmd_buffer);
   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pCopyBufferInfo->pRegions[i];
      tu5_emit_buf_copy_chunks(cmd_buffer,
                               src->iova + r->srcOffset,
                               dst->iova + r->dstOffset,
                               r->size);
   }
   tu5_blit2d_end(cmd_buffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                          const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, pInfo->srcBuffer);
   VK_FROM_HANDLE(tu5_image, dst, pInfo->dstImage);
   if (!src || !dst || !pInfo->regionCount)
      return;

   tu5_blit2d_begin(cmd_buffer);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      uint32_t row_texels = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
      uint32_t row_blocks = DIV_ROUND_UP(row_texels, dst->blockwidth);
      uint32_t buf_pitch = row_blocks * dst->blocksize;
      uint64_t buf_iova = src->iova + r->bufferOffset;
      uint32_t w = r->imageExtent.width;
      uint32_t h = r->imageExtent.height;
      uint32_t dx = (uint32_t) r->imageOffset.x;
      uint32_t dy = (uint32_t) r->imageOffset.y;

      if (tu5_blit2d_ok_fmt(dst->pipe_fmt, &dst->caps) &&
          (buf_iova & 0x3full) == 0 && (buf_pitch & 0x3fu) == 0) {
         if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_OP_DWORDS) != VK_SUCCESS)
            break;
         struct tu5_cs_writer cw = {
            .cur = cmd_buffer->cs.cur,
            .end = cmd_buffer->cs.end,
         };
         tu5_hw_emit_blit2d_img(&cw,
                                buf_iova, buf_pitch, align(buf_pitch * h, 64u),
                                dst->pipe_fmt, 0, 0,
                                dst->iova, dst->pitch, dst->array_pitch,
                                dst->pipe_fmt, dx, dy, w, h);
         cmd_buffer->cs.cur = cw.cur;
      } else {
         uint32_t nbw = DIV_ROUND_UP(w, dst->blockwidth);
         uint32_t nbh = DIV_ROUND_UP(h, dst->blockheight);
         uint32_t bx = dx / dst->blockwidth;
         uint32_t by = dy / dst->blockheight;
         uint32_t row_bytes = nbw * dst->blocksize;
         for (uint32_t y = 0; y < nbh; y++) {
            uint64_t s = buf_iova + (uint64_t) y * buf_pitch;
            uint64_t d = dst->iova + (uint64_t) (by + y) * dst->pitch + (uint64_t) bx * dst->blocksize;
            tu5_emit_buf_copy_chunks(cmd_buffer, s, d, row_bytes);
         }
      }
   }
   tu5_blit2d_end(cmd_buffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                          const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu5_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(tu_buffer, dst, pInfo->dstBuffer);
   if (!src || !dst || !pInfo->regionCount)
      return;

   tu5_blit2d_begin(cmd_buffer);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      uint32_t row_texels = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
      uint32_t row_blocks = DIV_ROUND_UP(row_texels, src->blockwidth);
      uint32_t buf_pitch = row_blocks * src->blocksize;
      uint64_t buf_iova = dst->iova + r->bufferOffset;
      uint32_t w = r->imageExtent.width;
      uint32_t h = r->imageExtent.height;
      uint32_t sx = (uint32_t) r->imageOffset.x;
      uint32_t sy = (uint32_t) r->imageOffset.y;

      if (tu5_blit2d_ok_fmt(src->pipe_fmt, &src->caps) &&
          (buf_iova & 0x3full) == 0 && (buf_pitch & 0x3fu) == 0) {
         if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_OP_DWORDS) != VK_SUCCESS)
            break;
         struct tu5_cs_writer cw = {
            .cur = cmd_buffer->cs.cur,
            .end = cmd_buffer->cs.end,
         };
         tu5_hw_emit_blit2d_img(&cw,
                                src->iova, src->pitch, src->array_pitch,
                                src->pipe_fmt, sx, sy,
                                buf_iova, buf_pitch, align(buf_pitch * h, 64u),
                                src->pipe_fmt, 0, 0, w, h);
         cmd_buffer->cs.cur = cw.cur;
      } else {
         uint32_t nbw = DIV_ROUND_UP(w, src->blockwidth);
         uint32_t nbh = DIV_ROUND_UP(h, src->blockheight);
         uint32_t bx = sx / src->blockwidth;
         uint32_t by = sy / src->blockheight;
         uint32_t row_bytes = nbw * src->blocksize;
         for (uint32_t y = 0; y < nbh; y++) {
            uint64_t s = src->iova + (uint64_t) (by + y) * src->pitch + (uint64_t) bx * src->blocksize;
            uint64_t d = buf_iova + (uint64_t) y * buf_pitch;
            tu5_emit_buf_copy_chunks(cmd_buffer, s, d, row_bytes);
         }
      }
   }
   tu5_blit2d_end(cmd_buffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyImage2(VkCommandBuffer commandBuffer,
                  const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu5_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(tu5_image, dst, pInfo->dstImage);
   if (!src || !dst || !pInfo->regionCount)
      return;

   tu5_blit2d_begin(cmd_buffer);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      if (tu5_blit2d_ok_fmt(src->pipe_fmt, &src->caps) &&
          tu5_blit2d_ok_fmt(dst->pipe_fmt, &dst->caps)) {
         if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_OP_DWORDS) != VK_SUCCESS)
            break;
         struct tu5_cs_writer cw = {
            .cur = cmd_buffer->cs.cur,
            .end = cmd_buffer->cs.end,
         };
         tu5_hw_emit_blit2d_img(&cw,
                                src->iova, src->pitch, src->array_pitch,
                                src->pipe_fmt,
                                (uint32_t) r->srcOffset.x, (uint32_t) r->srcOffset.y,
                                dst->iova, dst->pitch, dst->array_pitch,
                                dst->pipe_fmt,
                                (uint32_t) r->dstOffset.x, (uint32_t) r->dstOffset.y,
                                r->extent.width, r->extent.height);
         cmd_buffer->cs.cur = cw.cur;
      } else {
         uint32_t nbw = DIV_ROUND_UP(r->extent.width, src->blockwidth);
         uint32_t nbh = DIV_ROUND_UP(r->extent.height, src->blockheight);
         uint32_t sbx = (uint32_t) r->srcOffset.x / src->blockwidth;
         uint32_t sby = (uint32_t) r->srcOffset.y / src->blockheight;
         uint32_t dbx = (uint32_t) r->dstOffset.x / dst->blockwidth;
         uint32_t dby = (uint32_t) r->dstOffset.y / dst->blockheight;
         uint32_t row_bytes = nbw * src->blocksize;
         for (uint32_t y = 0; y < nbh; y++) {
            uint64_t s = src->iova + (uint64_t) (sby + y) * src->pitch + (uint64_t) sbx * src->blocksize;
            uint64_t d = dst->iova + (uint64_t) (dby + y) * dst->pitch + (uint64_t) dbx * dst->blocksize;
            tu5_emit_buf_copy_chunks(cmd_buffer, s, d, row_bytes);
         }
      }
   }
   tu5_blit2d_end(cmd_buffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                        const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BARRIER_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_barrier(&w, global_iova(cmd_buffer, seqno_dummy));
   cmd_buffer->cs.cur = w.cur;
}

static void
tu5_dispatch_common(VkCommandBuffer commandBuffer,
                    uint32_t baseGroupX,
                    uint32_t baseGroupY,
                    uint32_t baseGroupZ,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st || !st->compute_pipeline || !st->compute_pipeline->a5xx_priv)
      return;

   struct tu5_compute_pipeline *priv =
      (struct tu5_compute_pipeline *) st->compute_pipeline->a5xx_priv;

   struct tu5_stage_res_storage cs_res = {};
   tu5_build_stage_resources(cmd_buffer->device, st, priv->variant,
                             priv->shader_bo->map, &priv->maps, &cs_res);

   const struct ir3_shader_variant *v = priv->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   uint32_t dp_off = const_state->offsets.driver_param;
   if (v->constlen > dp_off) {
      struct ir3_driver_params_cs params = {
         .num_work_groups_x = groupCountX,
         .num_work_groups_y = groupCountY,
         .num_work_groups_z = groupCountZ,
         .work_dim = 3,
         .base_group_x = baseGroupX,
         .base_group_y = baseGroupY,
         .base_group_z = baseGroupZ,
         .subgroup_size = v->info.subgroup_size,
         .local_group_size_x = priv->prog.local_size[0],
         .local_group_size_y = priv->prog.local_size[1],
         .local_group_size_z = priv->prog.local_size[2],
         .subgroup_id_shift = util_logbase2(v->info.subgroup_size),
      };
      uint32_t start = dp_off * 4;
      uint32_t copy_bytes = MIN2(sizeof(params), (v->constlen - dp_off) * 16);
      if (start + copy_bytes / 4 <= ARRAY_SIZE(cs_res.consts)) {
         memcpy(cs_res.consts + start, &params, copy_bytes);
         cs_res.res.const_dwords = MAX2(cs_res.res.const_dwords, v->constlen * 4);
      }
   }

   uint32_t groups[3] = { groupCountX, groupCountY, groupCountZ };
   uint32_t need = tu5_hw_dispatch_dwords(&cs_res.res);
   if (tu_cs_reserve_space(&cmd_buffer->cs, need) != VK_SUCCESS)
      return;

   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_dispatch(&w, &priv->prog, &cs_res.res, groups,
                        global_iova(cmd_buffer, seqno_dummy));
   cmd_buffer->cs.cur = w.cur;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatch(VkCommandBuffer commandBuffer,
                uint32_t groupCountX,
                uint32_t groupCountY,
                uint32_t groupCountZ)
{
   tu5_dispatch_common(commandBuffer, 0, 0, 0,
                       groupCountX, groupCountY, groupCountZ);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatchBase(VkCommandBuffer commandBuffer,
                    uint32_t baseGroupX,
                    uint32_t baseGroupY,
                    uint32_t baseGroupZ,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   tu5_dispatch_common(commandBuffer, baseGroupX, baseGroupY, baseGroupZ,
                       groupCountX, groupCountY, groupCountZ);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_UpdateDescriptorSetWithTemplate(VkDevice device,
                                    VkDescriptorSet descriptorSet,
                                    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                    const void *pData)
{
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);
   if (!templ || !pData)
      return;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *e = &templ->entries[i];
      for (uint32_t j = 0; j < e->array_count; j++) {
         const void *src = (const uint8_t *) pData + e->offset + j * e->stride;
         VkWriteDescriptorSet w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptorSet,
            .dstBinding = e->binding,
            .dstArrayElement = e->array_element + j,
            .descriptorCount = 1,
            .descriptorType = e->type,
         };
         switch (e->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            w.pImageInfo = (const VkDescriptorImageInfo *) src;
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            w.pBufferInfo = (const VkDescriptorBufferInfo *) src;
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            w.pTexelBufferView = (const VkBufferView *) src;
            break;
         default:
            continue;
         }
         tu5_UpdateDescriptorSets(device, 1, &w, 0, NULL);
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdUpdateBuffer(VkCommandBuffer commandBuffer,
                    VkBuffer dstBuffer,
                    VkDeviceSize dstOffset,
                    VkDeviceSize dataSize,
                    const void *pData)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   if (!dst || !pData || !dataSize)
      return;

   const uint8_t *src = (const uint8_t *) pData;
   uint64_t total_dwords = dataSize / 4;
   for (uint64_t off_dw = 0; off_dw < total_dwords; ) {
      uint32_t chunk = (uint32_t) MIN2(total_dwords - off_dw, 256u);
      uint32_t tmp[256];
      memcpy(tmp, src + off_dw * 4, chunk * 4);
      if (tu_cs_reserve_space(&cmd_buffer->cs, 3 + chunk) != VK_SUCCESS)
         return;
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_mem_write(&w, dst->iova + dstOffset + off_dw * 4, tmp, chunk);
      cmd_buffer->cs.cur = w.cur;
      off_dw += chunk;
   }

   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BARRIER_DWORDS) == VK_SUCCESS) {
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_barrier(&w, global_iova(cmd_buffer, seqno_dummy));
      cmd_buffer->cs.cur = w.cur;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdFillBuffer(VkCommandBuffer commandBuffer,
                  VkBuffer dstBuffer,
                  VkDeviceSize dstOffset,
                  VkDeviceSize size,
                  uint32_t data)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   if (!dst || dstOffset >= dst->vk.size)
      return;

   VkDeviceSize actual = (size == VK_WHOLE_SIZE)
                            ? (dst->vk.size - dstOffset)
                            : MIN2(size, dst->vk.size - dstOffset);
   uint64_t total_dwords = actual / 4;
   if (!total_dwords)
      return;

   uint32_t fill[256];
   for (uint32_t i = 0; i < 256; i++)
      fill[i] = data;

   for (uint64_t off_dw = 0; off_dw < total_dwords; ) {
      uint32_t chunk = (uint32_t) MIN2(total_dwords - off_dw, 256u);
      if (tu_cs_reserve_space(&cmd_buffer->cs, 3 + chunk) != VK_SUCCESS)
         return;
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_mem_write(&w, dst->iova + dstOffset + off_dw * 4, fill, chunk);
      cmd_buffer->cs.cur = w.cur;
      off_dw += chunk;
   }

   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BARRIER_DWORDS) == VK_SUCCESS) {
      struct tu5_cs_writer w = {
         .cur = cmd_buffer->cs.cur,
         .end = cmd_buffer->cs.end,
      };
      tu5_hw_emit_barrier(&w, global_iova(cmd_buffer, seqno_dummy));
      cmd_buffer->cs.cur = w.cur;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndirect(VkCommandBuffer commandBuffer,
                    VkBuffer buffer,
                    VkDeviceSize offset,
                    uint32_t drawCount,
                    uint32_t stride)
{
   mesa_logw_once("turnip/a5xx: vkCmdDrawIndirect is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer,
                           VkBuffer buffer,
                           VkDeviceSize offset,
                           uint32_t drawCount,
                           uint32_t stride)
{
   mesa_logw_once("turnip/a5xx: vkCmdDrawIndexedIndirect is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatchIndirect(VkCommandBuffer commandBuffer,
                        VkBuffer buffer,
                        VkDeviceSize offset)
{
   mesa_logw_once("turnip/a5xx: vkCmdDispatchIndirect is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearColorImage(VkCommandBuffer commandBuffer,
                       VkImage image,
                       VkImageLayout imageLayout,
                       const VkClearColorValue *pColor,
                       uint32_t rangeCount,
                       const VkImageSubresourceRange *pRanges)
{
   mesa_logw_once("turnip/a5xx: vkCmdClearColorImage is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer,
                              VkImage image,
                              VkImageLayout imageLayout,
                              const VkClearDepthStencilValue *pDepthStencil,
                              uint32_t rangeCount,
                              const VkImageSubresourceRange *pRanges)
{
   mesa_logw_once("turnip/a5xx: vkCmdClearDepthStencilImage is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearAttachments(VkCommandBuffer commandBuffer,
                        uint32_t attachmentCount,
                        const VkClearAttachment *pAttachments,
                        uint32_t rectCount,
                        const VkClearRect *pRects)
{
   mesa_logw_once("turnip/a5xx: vkCmdClearAttachments is not yet implemented");
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer,
                            VkQueryPool queryPool,
                            uint32_t firstQuery,
                            uint32_t queryCount,
                            VkBuffer dstBuffer,
                            VkDeviceSize dstOffset,
                            VkDeviceSize stride,
                            VkQueryResultFlags flags)
{
   mesa_logw_once("turnip/a5xx: vkCmdCopyQueryPoolResults is not yet implemented");
}

struct tu5_blit3d_cache {
   struct tu_device *dev;
   struct ir3_shader *vs_shader;
   struct ir3_shader *fs_shader;
   struct ir3_shader_variant *vs;
   struct ir3_shader_variant *fs;
   struct tu_bo *vs_bo;
   struct tu_bo *fs_bo;
   struct tu5_gfx_prog_info prog;
   uint32_t vs_imm[TU5_MAX_GFX_CONST_DWORDS];
   uint32_t vs_imm_dwords;
   uint32_t fs_imm[TU5_MAX_GFX_CONST_DWORDS];
   uint32_t fs_imm_dwords;
};

static pthread_mutex_t tu5_blit3d_lock = PTHREAD_MUTEX_INITIALIZER;
static struct tu5_blit3d_cache g_blit3d;

void
tu5_device_cleanup(struct tu_device *dev)
{
   pthread_mutex_lock(&tu5_blit3d_lock);
   if (g_blit3d.dev == dev) {
      if (g_blit3d.vs_bo) tu_bo_finish(dev, g_blit3d.vs_bo);
      if (g_blit3d.fs_bo) tu_bo_finish(dev, g_blit3d.fs_bo);
      if (g_blit3d.vs_shader) ir3_shader_destroy(g_blit3d.vs_shader);
      if (g_blit3d.fs_shader) ir3_shader_destroy(g_blit3d.fs_shader);
      memset(&g_blit3d, 0, sizeof(g_blit3d));
   }
   pthread_mutex_unlock(&tu5_blit3d_lock);
}

static const uint32_t tu5_blit3d_vs_spv[] = {
   0x07230203u, 0x00010300u, 0x000d000au, 0x0000003au, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x0000001fu, 0x0000002cu,
   0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u, 0x4c474f4fu,
   0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u,
   0x00006576u, 0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u,
   0x69645f65u, 0x74636572u, 0x00657669u, 0x00040005u, 0x00000004u, 0x6e69616du,
   0x00000000u, 0x00030005u, 0x00000009u, 0x00000074u, 0x00060005u, 0x0000000cu,
   0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u, 0x0000001du,
   0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001du,
   0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001du,
   0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
   0x0000001du, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
   0x00070006u, 0x0000001du, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u,
   0x0065636eu, 0x00030005u, 0x0000001fu, 0x00000000u, 0x00040005u, 0x0000002cu,
   0x76755f76u, 0x00000000u, 0x00030005u, 0x0000002du, 0x00004350u, 0x00050006u,
   0x0000002du, 0x00000000u, 0x725f7675u, 0x00746365u, 0x00030005u, 0x0000002fu,
   0x00006370u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00050048u,
   0x0000001du, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x0000001du,
   0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001du, 0x00000002u,
   0x0000000bu, 0x00000003u, 0x00050048u, 0x0000001du, 0x00000003u, 0x0000000bu,
   0x00000004u, 0x00030047u, 0x0000001du, 0x00000002u, 0x00040047u, 0x0000002cu,
   0x0000001eu, 0x00000000u, 0x00050048u, 0x0000002du, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00030047u, 0x0000002du, 0x00000002u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
   0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u,
   0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u,
   0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
   0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u,
   0x00020014u, 0x0000000fu, 0x0004002bu, 0x00000006u, 0x00000011u, 0x40000000u,
   0x0004002bu, 0x00000006u, 0x00000012u, 0x00000000u, 0x0004002bu, 0x0000000au,
   0x00000015u, 0x00000002u, 0x00040017u, 0x00000019u, 0x00000006u, 0x00000004u,
   0x00040015u, 0x0000001au, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001au,
   0x0000001bu, 0x00000001u, 0x0004001cu, 0x0000001cu, 0x00000006u, 0x0000001bu,
   0x0006001eu, 0x0000001du, 0x00000019u, 0x00000006u, 0x0000001cu, 0x0000001cu,
   0x00040020u, 0x0000001eu, 0x00000003u, 0x0000001du, 0x0004003bu, 0x0000001eu,
   0x0000001fu, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000020u, 0x00000000u,
   0x0004002bu, 0x00000006u, 0x00000023u, 0x3f800000u, 0x00040020u, 0x00000029u,
   0x00000003u, 0x00000019u, 0x00040020u, 0x0000002bu, 0x00000003u, 0x00000007u,
   0x0004003bu, 0x0000002bu, 0x0000002cu, 0x00000003u, 0x0003001eu, 0x0000002du,
   0x00000019u, 0x00040020u, 0x0000002eu, 0x00000009u, 0x0000002du, 0x0004003bu,
   0x0000002eu, 0x0000002fu, 0x00000009u, 0x00040020u, 0x00000030u, 0x00000009u,
   0x00000019u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u,
   0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x000500aau, 0x0000000fu,
   0x00000010u, 0x0000000du, 0x0000000eu, 0x000600a9u, 0x00000006u, 0x00000013u,
   0x00000010u, 0x00000011u, 0x00000012u, 0x0004003du, 0x0000000au, 0x00000014u,
   0x0000000cu, 0x000500aau, 0x0000000fu, 0x00000016u, 0x00000014u, 0x00000015u,
   0x000600a9u, 0x00000006u, 0x00000017u, 0x00000016u, 0x00000011u, 0x00000012u,
   0x00050050u, 0x00000007u, 0x00000018u, 0x00000013u, 0x00000017u, 0x0003003eu,
   0x00000009u, 0x00000018u, 0x0004003du, 0x00000007u, 0x00000021u, 0x00000009u,
   0x0005008eu, 0x00000007u, 0x00000022u, 0x00000021u, 0x00000011u, 0x00050050u,
   0x00000007u, 0x00000024u, 0x00000023u, 0x00000023u, 0x00050083u, 0x00000007u,
   0x00000025u, 0x00000022u, 0x00000024u, 0x00050051u, 0x00000006u, 0x00000026u,
   0x00000025u, 0x00000000u, 0x00050051u, 0x00000006u, 0x00000027u, 0x00000025u,
   0x00000001u, 0x00070050u, 0x00000019u, 0x00000028u, 0x00000026u, 0x00000027u,
   0x00000012u, 0x00000023u, 0x00050041u, 0x00000029u, 0x0000002au, 0x0000001fu,
   0x00000020u, 0x0003003eu, 0x0000002au, 0x00000028u, 0x00050041u, 0x00000030u,
   0x00000031u, 0x0000002fu, 0x00000020u, 0x0004003du, 0x00000019u, 0x00000032u,
   0x00000031u, 0x0007004fu, 0x00000007u, 0x00000033u, 0x00000032u, 0x00000032u,
   0x00000000u, 0x00000001u, 0x0004003du, 0x00000007u, 0x00000034u, 0x00000009u,
   0x00050041u, 0x00000030u, 0x00000035u, 0x0000002fu, 0x00000020u, 0x0004003du,
   0x00000019u, 0x00000036u, 0x00000035u, 0x0007004fu, 0x00000007u, 0x00000037u,
   0x00000036u, 0x00000036u, 0x00000002u, 0x00000003u, 0x00050085u, 0x00000007u,
   0x00000038u, 0x00000034u, 0x00000037u, 0x00050081u, 0x00000007u, 0x00000039u,
   0x00000033u, 0x00000038u, 0x0003003eu, 0x0000002cu, 0x00000039u, 0x000100fdu,
   0x00010038u,
};

static const uint32_t tu5_blit3d_fs_spv[] = {
   0x07230203u, 0x00010300u, 0x000d000au, 0x00000014u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u,
   0x475f4c47u, 0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu,
   0x7269645fu, 0x69746365u, 0x00006576u, 0x00080004u, 0x475f4c47u, 0x4c474f4fu,
   0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x3074756fu,
   0x00000000u, 0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u, 0x00040005u,
   0x00000011u, 0x76755f76u, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu,
   0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00040047u,
   0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000001eu,
   0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
   0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
   0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu,
   0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u,
   0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u,
   0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u,
   0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u,
   0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u,
   0x0000000fu, 0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu,
   0x00000012u, 0x00000011u, 0x00050057u, 0x00000007u, 0x00000013u, 0x0000000eu,
   0x00000012u, 0x0003003eu, 0x00000009u, 0x00000013u, 0x000100fdu, 0x00010038u,
};

static bool
tu5_ensure_blit3d(struct tu_device *dev)
{
   if (g_blit3d.dev == dev && g_blit3d.vs_bo && g_blit3d.fs_bo)
      return true;
   if (g_blit3d.dev && g_blit3d.dev != dev)
      return false;

   VkShaderModuleCreateInfo vs_smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(tu5_blit3d_vs_spv),
      .pCode = tu5_blit3d_vs_spv,
   };
   VkShaderModuleCreateInfo fs_smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(tu5_blit3d_fs_spv),
      .pCode = tu5_blit3d_fs_spv,
   };
   VkPipelineShaderStageCreateInfo vs_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &vs_smci,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .pName = "main",
   };
   VkPipelineShaderStageCreateInfo fs_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_smci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };

   struct tu5_stage_maps vs_maps = {}, fs_maps = {};
   struct ir3_shader_variant *vsv = NULL, *fsv = NULL;
   struct ir3_shader *vs_sh = tu5_compile_gfx_stage(dev, 0, &vs_ci, &vs_maps, &vsv);
   struct ir3_shader *fs_sh = tu5_compile_gfx_stage(dev, 0, &fs_ci, &fs_maps, &fsv);
   if (!vs_sh || !fs_sh) {
      if (vs_sh) ir3_shader_destroy(vs_sh);
      if (fs_sh) ir3_shader_destroy(fs_sh);
      return false;
   }

   struct tu_bo *vs_bo = NULL, *fs_bo = NULL;
   struct vk_object_base dummy = {};
   if (tu5_upload_shader_bo(dev, &dummy, vsv, "tu5_blit3d_vs", &vs_bo) != VK_SUCCESS ||
       tu5_upload_shader_bo(dev, &dummy, fsv, "tu5_blit3d_fs", &fs_bo) != VK_SUCCESS) {
      if (vs_bo) tu_bo_finish(dev, vs_bo);
      if (fs_bo) tu_bo_finish(dev, fs_bo);
      ir3_shader_destroy(vs_sh);
      ir3_shader_destroy(fs_sh);
      return false;
   }

   struct ir3_shader_linkage l = {};
   ir3_link_shaders(&l, vsv, fsv, true);
   uint32_t pos_regid = ir3_find_output_regid(vsv, VARYING_SLOT_POS);
   uint32_t varmask[4] = { l.varmask[0], l.varmask[1], l.varmask[2], l.varmask[3] };
   if (VALIDREG(pos_regid))
      ir3_link_add(&l, VARYING_SLOT_POS, pos_regid, 0xf, l.max_loc);

   struct tu5_gfx_prog_info *p = &g_blit3d.prog;
   memset(p, 0, sizeof(*p));
   p->vs_iova = vs_bo->iova;
   p->vs_instrlen = vsv->instrlen;
   p->vs_constlen = vsv->constlen;
   p->vs_max_reg = vsv->info.max_reg;
   p->vs_max_half_reg = vsv->info.max_half_reg;
   p->vs_branchstack_hw = ir3_shader_branchstack_hw(vsv);
   p->vs_double_threadsize = vsv->info.double_threadsize;
   p->vtx_id_regid = ir3_find_sysval_regid(vsv, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   p->inst_id_regid = ir3_find_sysval_regid(vsv, SYSTEM_VALUE_INSTANCE_ID);
   p->vs_out_cnt = MIN2(l.cnt, (uint32_t) TU5_MAX_VS_VARS);
   p->vs_max_loc = l.max_loc;
   for (uint32_t v = 0; v < p->vs_out_cnt; v++) {
      p->vs_vars[v].regid = l.var[v].regid;
      p->vs_vars[v].compmask = l.var[v].compmask;
      p->vs_vars[v].loc = l.var[v].loc;
   }
   memcpy(p->varmask, varmask, sizeof(varmask));

   p->fs_iova = fs_bo->iova;
   p->fs_instrlen = fsv->instrlen;
   p->fs_constlen = fsv->constlen;
   p->fs_max_reg = fsv->info.max_reg;
   p->fs_max_half_reg = fsv->info.max_half_reg;
   p->fs_branchstack_hw = ir3_shader_branchstack_hw(fsv);
   p->fs_double_threadsize = fsv->info.double_threadsize;
   p->fs_total_in = fsv->total_in;
   p->num_rts = 1;
   uint32_t cr = ir3_find_output_regid(fsv, FRAG_RESULT_DATA0);
   p->color_regid[0] = cr;
   p->color_half[0] = VALIDREG(cr) && (cr & HALF_REG_ID);
   for (uint32_t j = 0; j < 6; j++)
      p->ij_regid[j] = ir3_find_sysval_regid(fsv,
         (gl_system_value) (SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + j));
   p->coord_regid = regid(63, 0);
   p->zwcoord_regid = regid(63, 0);
   p->face_regid = regid(63, 0);
   p->samp_id_regid = regid(63, 0);
   p->samp_mask_regid = regid(63, 0);
   p->fs_need_pixlod = fsv->need_pixlod;
   p->psize_loc = 0xff;
   p->rast.line_width = 1.0f;
   p->zsa.depth_op = TU5_CMP_ALWAYS;
   p->blend.attachment_count = 1;
   p->blend.mrt[0].write_mask = 0xf;

   tu5_extract_consts(vsv, vs_bo->map, g_blit3d.vs_imm,
                      ARRAY_SIZE(g_blit3d.vs_imm), &g_blit3d.vs_imm_dwords);
   tu5_extract_consts(fsv, fs_bo->map, g_blit3d.fs_imm,
                      ARRAY_SIZE(g_blit3d.fs_imm), &g_blit3d.fs_imm_dwords);

   g_blit3d.dev = dev;
   g_blit3d.vs_shader = vs_sh;
   g_blit3d.fs_shader = fs_sh;
   g_blit3d.vs = vsv;
   g_blit3d.fs = fsv;
   g_blit3d.vs_bo = vs_bo;
   g_blit3d.fs_bo = fs_bo;
   return true;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBlitImage2(VkCommandBuffer commandBuffer,
                  const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu5_image, src, pBlitImageInfo->srcImage);
   VK_FROM_HANDLE(tu5_image, dst, pBlitImageInfo->dstImage);
   if (!src || !dst || !pBlitImageInfo->regionCount)
      return;

   bool linear_filter = (pBlitImageInfo->filter == VK_FILTER_LINEAR);
   bool can_2d_base = tu5_blit2d_ok_fmt(src->pipe_fmt, &src->caps) &&
                      tu5_blit2d_ok_fmt(dst->pipe_fmt, &dst->caps);

   for (uint32_t i = 0; i < pBlitImageInfo->regionCount; i++) {
      const VkImageBlit2 *r = &pBlitImageInfo->pRegions[i];
      int32_t sx0 = r->srcOffsets[0].x, sy0 = r->srcOffsets[0].y;
      int32_t sx1 = r->srcOffsets[1].x, sy1 = r->srcOffsets[1].y;
      int32_t dx0 = r->dstOffsets[0].x, dy0 = r->dstOffsets[0].y;
      int32_t dx1 = r->dstOffsets[1].x, dy1 = r->dstOffsets[1].y;
      int32_t sw = sx1 - sx0, sh = sy1 - sy0;
      int32_t dw = dx1 - dx0, dh = dy1 - dy0;

      if (can_2d_base && sw > 0 && sh > 0 && dw == sw && dh == sh) {
         tu5_blit2d_begin(cmd_buffer);
         if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_BLIT2D_OP_DWORDS) == VK_SUCCESS) {
            struct tu5_cs_writer cw = {
               .cur = cmd_buffer->cs.cur,
               .end = cmd_buffer->cs.end,
            };
            tu5_hw_emit_blit2d_img(&cw,
                                   src->iova, src->pitch, src->array_pitch,
                                   src->pipe_fmt, (uint32_t) sx0, (uint32_t) sy0,
                                   dst->iova, dst->pitch, dst->array_pitch,
                                   dst->pipe_fmt, (uint32_t) dx0, (uint32_t) dy0,
                                   (uint32_t) dw, (uint32_t) dh);
            cmd_buffer->cs.cur = cw.cur;
         }
         tu5_blit2d_end(cmd_buffer);
         continue;
      }

      if (!src->caps.has_tex || src->is_depth || !dst->caps.has_rb || dst->is_depth)
         continue;

      pthread_mutex_lock(&tu5_blit3d_lock);
      bool ok = tu5_ensure_blit3d(cmd_buffer->device);
      if (!ok) {
         pthread_mutex_unlock(&tu5_blit3d_lock);
         continue;
      }

      struct tu5_mrt_desc mrt = {
         .iova = dst->iova,
         .pitch = dst->pitch,
         .array_pitch = dst->array_pitch,
         .fmt = dst->pipe_fmt,
         .valid = true,
      };
      float inv_sw = 1.0f / (float) MAX2(src->extent.width, 1u);
      float inv_sh = 1.0f / (float) MAX2(src->extent.height, 1u);
      float uv_f[4] = {
         (float) sx0 * inv_sw,
         (float) sy0 * inv_sh,
         (float) (sx1 - sx0) * inv_sw,
         (float) (sy1 - sy0) * inv_sh,
      };
      uint32_t vs_consts[TU5_MAX_GFX_CONST_DWORDS];
      memcpy(vs_consts, g_blit3d.vs_imm, sizeof(vs_consts));
      memcpy(vs_consts, uv_f, sizeof(uv_f));

      struct tu5_tex_desc tex = {
         .iova = src->iova,
         .width = src->extent.width,
         .height = src->extent.height,
         .depth = src->extent.depth ? src->extent.depth : 1,
         .pitch = src->pitch,
         .array_pitch = src->array_pitch,
         .pitchalign = src->pitchalign,
         .fmt = src->pipe_fmt,
         .swiz = { TU5_SWIZ_X, TU5_SWIZ_Y, TU5_SWIZ_Z, TU5_SWIZ_W },
         .miplevels = 1,
         .valid = true,
      };
      struct tu5_sampler_desc samp = {
         .min_filter = linear_filter ? TU5_FILTER_LINEAR : TU5_FILTER_NEAREST,
         .mag_filter = linear_filter ? TU5_FILTER_LINEAR : TU5_FILTER_NEAREST,
         .wrap_s = TU5_WRAP_CLAMP_TO_EDGE,
         .wrap_t = TU5_WRAP_CLAMP_TO_EDGE,
         .wrap_r = TU5_WRAP_CLAMP_TO_EDGE,
      };
      struct tu5_stage_resources vs_res = {
         .consts = vs_consts,
         .const_dwords = MAX2(g_blit3d.vs_imm_dwords, 4u),
      };
      struct tu5_stage_resources fs_res = {
         .texs = &tex,
         .tex_cnt = 1,
         .samps = &samp,
         .samp_cnt = 1,
         .consts = g_blit3d.fs_imm,
         .const_dwords = g_blit3d.fs_imm_dwords,
      };
      struct tu5_viewport_scissor vp = {
         .x = (float) MIN2(dx0, dx1),
         .y = (float) MIN2(dy0, dy1),
         .width = (float) abs(dw),
         .height = (float) abs(dh),
         .min_depth = 0.0f,
         .max_depth = 1.0f,
         .sc_x = MIN2(dx0, dx1),
         .sc_y = MIN2(dy0, dy1),
         .sc_w = (uint32_t) abs(dw),
         .sc_h = (uint32_t) abs(dh),
      };
      struct tu5_draw_info draw = {
         .prim = TU5_PRIM_TRIANGLE_LIST,
         .count = 3,
         .instance_count = 1,
      };

      uint32_t need = TU5_HW_SYSMEM_BEGIN_DWORDS +
                      tu5_hw_gfx_draw_dwords(0, &vs_res, &fs_res) +
                      TU5_HW_SYSMEM_END_DWORDS;
      if (tu_cs_reserve_space(&cmd_buffer->cs, need) == VK_SUCCESS) {
         struct tu5_cs_writer cw = {
            .cur = cmd_buffer->cs.cur,
            .end = cmd_buffer->cs.end,
         };
         tu5_hw_emit_sysmem_begin(&cw, dst->extent.width, dst->extent.height, &mrt, 1, NULL);
         tu5_hw_emit_gfx_draw(&cw, &g_blit3d.prog, &vp, NULL, 0, NULL, 0, &vs_res, &fs_res, &draw);
         tu5_hw_emit_sysmem_end(&cw, global_iova(cmd_buffer, seqno_dummy));
         cmd_buffer->cs.cur = cw.cur;
      }
      pthread_mutex_unlock(&tu5_blit3d_lock);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdResolveImage2(VkCommandBuffer commandBuffer,
                     const VkResolveImageInfo2 *pResolveImageInfo)
{
   mesa_logw_once("turnip/a5xx: vkCmdResolveImage2 is not yet implemented");
}

void
tu5_override_device_entrypoints(struct vk_device_dispatch_table *table)
{
   table->BeginCommandBuffer = tu5_BeginCommandBuffer;
   table->EndCommandBuffer = tu5_EndCommandBuffer;
   table->UpdateDescriptorSets = tu5_UpdateDescriptorSets;
   table->CreateComputePipelines = tu5_CreateComputePipelines;
   table->CreateGraphicsPipelines = tu5_CreateGraphicsPipelines;
   table->DestroyPipeline = tu5_DestroyPipeline;
   table->CreateImage = tu5_CreateImage;
   table->DestroyImage = tu5_DestroyImage;
   table->GetImageMemoryRequirements = tu5_GetImageMemoryRequirements;
   table->GetImageMemoryRequirements2 = tu5_GetImageMemoryRequirements2;
   table->BindImageMemory = vk_common_BindImageMemory;
   table->BindImageMemory2 = tu5_BindImageMemory2;
   table->GetImageSubresourceLayout = tu5_GetImageSubresourceLayout;
   table->CreateImageView = tu5_CreateImageView;
   table->DestroyImageView = tu5_DestroyImageView;
   table->CreateSampler = tu5_CreateSampler;
   table->DestroySampler = tu5_DestroySampler;
   table->CreateRenderPass = vk_common_CreateRenderPass;
   table->CreateRenderPass2 = tu5_CreateRenderPass2;
   table->DestroyRenderPass = tu5_DestroyRenderPass;
   table->CreateFramebuffer = tu5_CreateFramebuffer;
   table->DestroyFramebuffer = tu5_DestroyFramebuffer;
   table->CmdBindPipeline = tu5_CmdBindPipeline;
   table->CmdBindDescriptorSets = tu5_CmdBindDescriptorSets;
   table->CmdPushConstants = tu5_CmdPushConstants;
   table->CmdBindVertexBuffers = tu5_CmdBindVertexBuffers;
   table->CmdBindIndexBuffer = tu5_CmdBindIndexBuffer;
   table->CmdSetViewport = tu5_CmdSetViewport;
   table->CmdSetScissor = tu5_CmdSetScissor;
   table->CmdBeginRenderPass = vk_common_CmdBeginRenderPass;
   table->CmdBeginRenderPass2 = tu5_CmdBeginRenderPass2;
   table->CmdEndRenderPass = vk_common_CmdEndRenderPass;
   table->CmdEndRenderPass2 = tu5_CmdEndRenderPass2;
   table->CmdCopyBuffer = vk_common_CmdCopyBuffer;
   table->CmdCopyBuffer2 = tu5_CmdCopyBuffer2;
   table->CmdCopyBufferToImage = vk_common_CmdCopyBufferToImage;
   table->CmdCopyBufferToImage2 = tu5_CmdCopyBufferToImage2;
   table->CmdCopyImageToBuffer = vk_common_CmdCopyImageToBuffer;
   table->CmdCopyImageToBuffer2 = tu5_CmdCopyImageToBuffer2;
   table->CmdCopyImage = vk_common_CmdCopyImage;
   table->CmdCopyImage2 = tu5_CmdCopyImage2;
   table->CmdPipelineBarrier = vk_common_CmdPipelineBarrier;
   table->CmdPipelineBarrier2 = tu5_CmdPipelineBarrier2;
   table->CmdDispatch = tu5_CmdDispatch;
   table->CmdDispatchBase = tu5_CmdDispatchBase;
   table->CmdDispatchBaseKHR = tu5_CmdDispatchBase;
   table->CreateDescriptorUpdateTemplate = vk_common_CreateDescriptorUpdateTemplate;
   table->CreateDescriptorUpdateTemplateKHR = vk_common_CreateDescriptorUpdateTemplate;
   table->DestroyDescriptorUpdateTemplate = vk_common_DestroyDescriptorUpdateTemplate;
   table->DestroyDescriptorUpdateTemplateKHR = vk_common_DestroyDescriptorUpdateTemplate;
   table->UpdateDescriptorSetWithTemplate = tu5_UpdateDescriptorSetWithTemplate;
   table->UpdateDescriptorSetWithTemplateKHR = tu5_UpdateDescriptorSetWithTemplate;
   table->CmdDraw = tu5_CmdDraw;
   table->CmdDrawIndexed = tu5_CmdDrawIndexed;
   table->CmdDrawIndirect = tu5_CmdDrawIndirect;
   table->CmdDrawIndexedIndirect = tu5_CmdDrawIndexedIndirect;
   table->CmdDispatchIndirect = tu5_CmdDispatchIndirect;
   table->CmdUpdateBuffer = tu5_CmdUpdateBuffer;
   table->CmdFillBuffer = tu5_CmdFillBuffer;
   table->CmdClearColorImage = tu5_CmdClearColorImage;
   table->CmdClearDepthStencilImage = tu5_CmdClearDepthStencilImage;
   table->CmdClearAttachments = tu5_CmdClearAttachments;
   table->CmdCopyQueryPoolResults = tu5_CmdCopyQueryPoolResults;
   table->CmdBlitImage = vk_common_CmdBlitImage;
   table->CmdBlitImage2 = tu5_CmdBlitImage2;
   table->CmdResolveImage = vk_common_CmdResolveImage;
   table->CmdResolveImage2 = tu5_CmdResolveImage2;
}
