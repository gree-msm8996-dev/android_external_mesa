/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 *
 * Milestone 1 + 2A A5xx (Adreno 530) compute + sysmem graphics Vulkan 1.0 backend.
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
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
#include "vk_pipeline.h"

#define TU5_MAX_SSBOS     32
#define TU5_MAX_VTX_BUFS  8
#define TU5_MAX_VTX_ATTRS 16

struct tu5_buf_desc {
   uint64_t iova;
   uint64_t size;
   uint32_t type;
   uint32_t valid;
};
static_assert(sizeof(struct tu5_buf_desc) <= 64, "tu5_buf_desc too large");

struct tu5_ssbo_binding {
   uint32_t set;
   uint32_t binding;
};

struct tu5_compute_pipeline {
   struct ir3_shader *shader;
   struct ir3_shader_variant *variant;
   struct tu_bo *shader_bo;
   struct tu5_cs_prog_info prog;
   struct tu5_ssbo_binding ssbo_map[TU5_MAX_SSBOS];
   uint32_t ssbo_count;
};

struct tu5_gfx_pipeline {
   struct ir3_shader *vs_shader;
   struct ir3_shader *fs_shader;
   struct ir3_shader_variant *vs;
   struct ir3_shader_variant *fs;
   struct tu_bo *vs_bo;
   struct tu_bo *fs_bo;
   struct tu5_gfx_prog_info prog;
   struct tu5_vtx_attr_desc vtx_attrs[TU5_MAX_VTX_ATTRS];
   uint32_t vtx_attr_cnt;
   uint32_t binding_strides[TU5_MAX_VTX_BUFS];
   bool has_static_vp;
   bool has_static_sc;
   struct tu5_viewport_scissor static_vp;
};

struct tu5_image {
   struct vk_object_base base;
   VkFormat format;
   VkExtent3D extent;
   enum tu5_color_fmt hw_fmt;
   uint32_t pitch;
   uint32_t array_pitch;
   uint64_t size;
   uint64_t iova;
   struct tu_bo *bo;
};

struct tu5_image_view {
   struct vk_object_base base;
   struct tu5_image *image;
   VkFormat format;
};

struct tu5_render_pass {
   struct vk_object_base base;
   uint32_t attachment_count;
   VkFormat formats[8];
};

struct tu5_framebuffer {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   uint32_t attachment_count;
   struct tu5_image_view *attachments[8];
};

struct tu5_cmd_state {
   struct tu_pipeline *compute_pipeline;
   struct tu_pipeline *gfx_pipeline;
   struct tu_descriptor_set *sets[MAX_SETS];
   uint32_t dynamic_offsets[MAX_SETS][MAX_DYNAMIC_UNIFORM_BUFFERS + MAX_DYNAMIC_STORAGE_BUFFERS];
   uint8_t push_constants[MAX_PUSH_CONSTANTS_SIZE];

   bool in_render_pass;
   struct tu5_framebuffer *fb;
   struct tu_buffer *vtx_bufs[TU5_MAX_VTX_BUFS];
   VkDeviceSize vtx_offsets[TU5_MAX_VTX_BUFS];
   bool has_dyn_vp;
   bool has_dyn_sc;
   struct tu5_viewport_scissor dyn_vp;
};

static enum tu5_color_fmt
tu5_vk_to_color_fmt(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_B8G8R8A8_UNORM:
      return TU5_FMT_B8G8R8A8_UNORM;
   case VK_FORMAT_R8G8B8A8_SRGB:
      return TU5_FMT_R8G8B8A8_SRGB;
   case VK_FORMAT_R8G8B8A8_UNORM:
   default:
      return TU5_FMT_R8G8B8A8_UNORM;
   }
}

static bool
tu5_vk_to_vtx_fmt(VkFormat fmt, enum tu5_vtx_fmt *out)
{
   switch (fmt) {
   case VK_FORMAT_R32G32_SFLOAT:
      *out = TU5_VFMT_R32G32_FLOAT;
      return true;
   case VK_FORMAT_R32G32B32_SFLOAT:
      *out = TU5_VFMT_R32G32B32_FLOAT;
      return true;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      *out = TU5_VFMT_R32G32B32A32_FLOAT;
      return true;
   default:
      return false;
   }
}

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

/* ---- Linear VkImage / VkImageView ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateImage(VkDevice _device,
                const VkImageCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkImage *pImage)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   if (pCreateInfo->format != VK_FORMAT_R8G8B8A8_UNORM &&
       pCreateInfo->format != VK_FORMAT_B8G8R8A8_UNORM &&
       pCreateInfo->format != VK_FORMAT_R8G8B8A8_SRGB) {
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   struct tu5_image *img = (struct tu5_image *)
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*img), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!img)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&dev->vk, &img->base, VK_OBJECT_TYPE_IMAGE);
   img->format = pCreateInfo->format;
   img->extent = pCreateInfo->extent;
   img->hw_fmt = tu5_vk_to_color_fmt(pCreateInfo->format);
   /* A530 RB_MRT_PITCH asserts 64-byte alignment. */
   img->pitch = align(pCreateInfo->extent.width * 4u, 64u);
   img->array_pitch = align(img->pitch * pCreateInfo->extent.height, 64u);
   img->size = align((uint64_t) img->array_pitch, 4096u);

   *pImage = (VkImage) (uintptr_t) img;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyImage(VkDevice _device,
                 VkImage _image,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   struct tu5_image *img = (struct tu5_image *) (uintptr_t) _image;
   if (!img)
      return;
   vk_object_base_finish(&img->base);
   vk_free2(&dev->vk.alloc, pAllocator, img);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageMemoryRequirements(VkDevice _device,
                               VkImage _image,
                               VkMemoryRequirements *pMemoryRequirements)
{
   struct tu5_image *img = (struct tu5_image *) (uintptr_t) _image;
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
      struct tu5_image *img = (struct tu5_image *) (uintptr_t) pBindInfos[i].image;
      VK_FROM_HANDLE(tu_device_memory, mem, pBindInfos[i].memory);
      img->bo = mem->bo;
      img->iova = mem->bo->iova + pBindInfos[i].memoryOffset;
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageSubresourceLayout(VkDevice _device,
                              VkImage _image,
                              const VkImageSubresource *pSubresource,
                              VkSubresourceLayout *pLayout)
{
   struct tu5_image *img = (struct tu5_image *) (uintptr_t) _image;
   memset(pLayout, 0, sizeof(*pLayout));
   pLayout->offset = 0;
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
   view->image = (struct tu5_image *) (uintptr_t) pCreateInfo->image;
   view->format = pCreateInfo->format;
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
   pass->attachment_count = MIN2(pCreateInfo->attachmentCount, 8u);
   for (uint32_t i = 0; i < pass->attachment_count; i++)
      pass->formats[i] = pCreateInfo->pAttachments[i].format;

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
   fb->attachment_count = MIN2(pCreateInfo->attachmentCount, 8u);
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
            struct tu5_buf_desc *dst =
               (struct tu5_buf_desc *) ((uint8_t *) set->mapped_ptr + byte_off);
            if (buf) {
               uint64_t size = info->range == VK_WHOLE_SIZE ?
                  (buf->vk.size - info->offset) : info->range;
               *dst = (struct tu5_buf_desc) {
                  .iova = buf->iova + info->offset,
                  .size = size,
                  .type = (uint32_t) write->descriptorType,
                  .valid = 1,
               };
            } else {
               memset(dst, 0, sizeof(*dst));
            }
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

/* ---- NIR descriptor lowering (Vulkan -> flat A5xx IBO index) ---- */

struct tu5_desc_lower_state {
   struct tu5_ssbo_binding *ssbo_map;
   uint32_t ssbo_count;
};

static uint32_t
tu5_get_or_add_ssbo(struct tu5_desc_lower_state *st, uint32_t set, uint32_t binding)
{
   for (uint32_t i = 0; i < st->ssbo_count; i++) {
      if (st->ssbo_map[i].set == set && st->ssbo_map[i].binding == binding)
         return i;
   }
   assert(st->ssbo_count < TU5_MAX_SSBOS);
   uint32_t idx = st->ssbo_count++;
   st->ssbo_map[idx] = { .set = set, .binding = binding };
   return idx;
}

static bool
tu5_lower_desc_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct tu5_desc_lower_state *st = (struct tu5_desc_lower_state *) data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      VkDescriptorType desc_type = (VkDescriptorType) nir_intrinsic_desc_type(intr);
      uint32_t set = nir_intrinsic_desc_set(intr);
      uint32_t binding = nir_intrinsic_binding(intr);
      if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          desc_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
         uint32_t slot = tu5_get_or_add_ssbo(st, set, binding);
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
tu5_lower_vulkan_descriptors(nir_shader *nir,
                             struct tu5_ssbo_binding *ssbo_map,
                             uint32_t *out_ssbo_count)
{
   struct tu5_desc_lower_state st = {
      .ssbo_map = ssbo_map,
      .ssbo_count = 0,
   };
   nir_shader_intrinsics_pass(nir, tu5_lower_desc_instr,
                              nir_metadata_control_flow, &st);
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
      uint32_t slot = tu5_get_or_add_ssbo(&st, var->data.descriptor_set,
                                          var->data.binding);
      var->data.location = slot;
      var->data.driver_location = slot;
   }
   nir->info.num_ssbos = st.ssbo_count;
   *out_ssbo_count = st.ssbo_count;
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
         .has_base_workgroup_id = false,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_32bit_index_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      tu5_lower_vulkan_descriptors(nir, priv->ssbo_map, &priv->ssbo_count);
      NIR_PASS(_, nir, nir_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);

      struct ir3_shader_options shader_opts = {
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
         .has_ssbo = v->has_ssbo || (priv->ssbo_count > 0),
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
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs,
                               nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs,
                               nir->info.stage);
   ir3_nir_lower_io_to_temporaries(nir);

   struct ir3_shader_options shader_opts = {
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
      priv->vs_shader = tu5_compile_gfx_stage(dev, flags, vs_ci, &priv->vs);
      priv->fs_shader = tu5_compile_gfx_stage(dev, flags, fs_ci, &priv->fs);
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
      if (pos_regid != regid(63, 0))
         ir3_link_add(&l, VARYING_SLOT_POS, pos_regid, 0xf, l.max_loc);
      if (psize_regid != regid(63, 0)) {
         psize_loc = l.max_loc;
         ir3_link_add(&l, VARYING_SLOT_PSIZ, psize_regid, 0x1, l.max_loc);
      }

      struct tu5_gfx_prog_info *pg = &priv->prog;
      pg->vs_iova = priv->vs_bo->iova;
      pg->vs_instrlen = priv->vs->instrlen;
      pg->vs_constlen = priv->vs->constlen;
      pg->vs_max_reg = priv->vs->info.max_reg;
      pg->vs_max_half_reg = priv->vs->info.max_half_reg;
      pg->vs_branchstack_hw = ir3_shader_branchstack_hw(priv->vs);
      pg->vs_double_threadsize = priv->vs->info.double_threadsize;
      pg->vs_writes_psize = priv->vs->writes_psize;
      pg->vs_need_pixlod = priv->vs->need_pixlod;
      pg->vtx_id_regid = ir3_find_sysval_regid(priv->vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
      pg->inst_id_regid = ir3_find_sysval_regid(priv->vs, SYSTEM_VALUE_INSTANCE_ID);
      pg->vs_out_cnt = MIN2(l.cnt, TU5_MAX_VS_VARS);
      pg->vs_max_loc = l.max_loc;
      for (uint32_t v = 0; v < pg->vs_out_cnt; v++) {
         pg->vs_vars[v].regid = l.var[v].regid;
         pg->vs_vars[v].compmask = l.var[v].compmask;
         pg->vs_vars[v].loc = l.var[v].loc;
      }
      memcpy(pg->varmask, l.varmask, sizeof(pg->varmask));

      pg->fs_iova = priv->fs_bo->iova;
      pg->fs_instrlen = priv->fs->instrlen;
      pg->fs_constlen = priv->fs->constlen;
      pg->fs_max_reg = priv->fs->info.max_reg;
      pg->fs_max_half_reg = priv->fs->info.max_half_reg;
      pg->fs_branchstack_hw = ir3_shader_branchstack_hw(priv->fs);
      pg->fs_double_threadsize = priv->fs->info.double_threadsize;
      pg->fs_total_in = priv->fs->total_in;
      pg->fs_frag_face = priv->fs->frag_face;
      pg->fs_need_pixlod = priv->fs->need_pixlod;
      pg->psize_loc = psize_loc;
      pg->num_rts = 1;
      for (uint32_t r = 0; r < 8; r++) {
         uint32_t rid = ir3_find_output_regid(priv->fs, FRAG_RESULT_DATA0 + r);
         pg->color_regid[r] = rid;
         pg->color_half[r] = (rid != regid(63, 0)) && (rid & HALF_REG_ID);
      }
      for (uint32_t k = 0; k < 6; k++)
         pg->ij_regid[k] = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + k);
      pg->coord_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_FRAG_COORD);
      pg->zwcoord_regid = (pg->coord_regid != regid(63, 0)) ? (pg->coord_regid + 2) : regid(63, 0);
      pg->fragcoord_compmask = priv->fs->fragcoord_compmask;
      pg->face_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_FRONT_FACE);
      pg->samp_id_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_SAMPLE_ID);
      pg->samp_mask_regid = ir3_find_sysval_regid(priv->fs, SYSTEM_VALUE_SAMPLE_MASK_IN);

      tu5_extract_consts(priv->vs, priv->vs_bo->map,
                         pg->vs_consts, TU5_MAX_GFX_CONST_DWORDS, &pg->vs_const_dwords);
      tu5_extract_consts(priv->fs, priv->fs_bo->map,
                         pg->fs_consts, TU5_MAX_GFX_CONST_DWORDS, &pg->fs_const_dwords);

      /* Vertex input state */
      if (ci->pVertexInputState) {
         const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
         for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) {
            uint32_t bind = vi->pVertexBindingDescriptions[b].binding;
            if (bind < TU5_MAX_VTX_BUFS)
               priv->binding_strides[bind] = vi->pVertexBindingDescriptions[b].stride;
         }
         for (uint32_t a = 0; a < vi->vertexAttributeDescriptionCount && priv->vtx_attr_cnt < TU5_MAX_VTX_ATTRS; a++) {
            const VkVertexInputAttributeDescription *ad = &vi->pVertexAttributeDescriptions[a];
            enum tu5_vtx_fmt vf;
            if (!tu5_vk_to_vtx_fmt(ad->format, &vf))
               continue;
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

   struct tu5_framebuffer *fb =
      (struct tu5_framebuffer *) (uintptr_t) pRenderPassBegin->framebuffer;
   st->in_render_pass = true;
   st->fb = fb;

   struct tu5_mrt_desc mrt0 = {};
   const struct tu5_mrt_desc *mrt0_ptr = NULL;
   if (fb && fb->attachment_count > 0 && fb->attachments[0] && fb->attachments[0]->image) {
      struct tu5_image *img = fb->attachments[0]->image;
      mrt0 = (struct tu5_mrt_desc) {
         .iova = img->iova,
         .pitch = img->pitch,
         .array_pitch = img->array_pitch,
         .fmt = img->hw_fmt,
      };
      mrt0_ptr = &mrt0;
   }

   if (tu_cs_reserve_space(&cmd_buffer->cs, TU5_HW_SYSMEM_BEGIN_DWORDS) != VK_SUCCESS)
      return;
   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_sysmem_begin(&w, fb->width, fb->height, mrt0_ptr);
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

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDraw(VkCommandBuffer commandBuffer,
            uint32_t vertexCount,
            uint32_t instanceCount,
            uint32_t firstVertex,
            uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd_buffer);
   if (!st || !st->in_render_pass || !st->fb ||
       !st->gfx_pipeline || !st->gfx_pipeline->a5xx_priv)
      return;

   struct tu5_gfx_pipeline *priv =
      (struct tu5_gfx_pipeline *) st->gfx_pipeline->a5xx_priv;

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

   uint32_t need = tu5_hw_gfx_draw_dwords(
      priv->vtx_attr_cnt,
      priv->prog.vs_const_dwords ? ((priv->prog.vs_const_dwords + 15u) & ~15u) : 0,
      priv->prog.fs_const_dwords ? ((priv->prog.fs_const_dwords + 15u) & ~15u) : 0);
   if (tu_cs_reserve_space(&cmd_buffer->cs, need) != VK_SUCCESS)
      return;

   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_gfx_draw(&w, &priv->prog, &vp,
                        vbs, TU5_MAX_VTX_BUFS,
                        priv->vtx_attrs, priv->vtx_attr_cnt,
                        vertexCount, instanceCount, firstVertex, firstInstance);
   cmd_buffer->cs.cur = w.cur;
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

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatch(VkCommandBuffer commandBuffer,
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

   struct tu5_ssbo_desc ssbos[TU5_MAX_SSBOS] = {};
   for (uint32_t i = 0; i < priv->ssbo_count; i++) {
      uint32_t set_idx = priv->ssbo_map[i].set;
      uint32_t bnd_idx = priv->ssbo_map[i].binding;
      struct tu_descriptor_set *set = set_idx < MAX_SETS ? st->sets[set_idx] : NULL;
      if (!set || !set->layout || bnd_idx >= set->layout->binding_count)
         continue;
      const struct tu_descriptor_set_binding_layout *binding =
         &set->layout->binding[bnd_idx];
      const struct tu5_buf_desc *desc =
         (const struct tu5_buf_desc *) ((const uint8_t *) set->mapped_ptr +
                                        binding->offset);
      if (desc->valid) {
         ssbos[i].iova = desc->iova;
         ssbos[i].size = (uint32_t) MIN2(desc->size, UINT32_MAX);
      }
   }

   const struct ir3_shader_variant *v = priv->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   uint32_t const_dwords = 0;
   uint32_t const_buf[64] = {};
   tu5_extract_consts(v, priv->shader_bo->map,
                      const_buf, ARRAY_SIZE(const_buf), &const_dwords);

   uint32_t dp_off = const_state->offsets.driver_param;
   if (v->constlen > dp_off) {
      struct ir3_driver_params_cs params = {
         .num_work_groups_x = groupCountX,
         .num_work_groups_y = groupCountY,
         .num_work_groups_z = groupCountZ,
         .work_dim = 3,
         .base_group_x = 0,
         .base_group_y = 0,
         .base_group_z = 0,
         .subgroup_size = v->info.subgroup_size,
         .local_group_size_x = priv->prog.local_size[0],
         .local_group_size_y = priv->prog.local_size[1],
         .local_group_size_z = priv->prog.local_size[2],
         .subgroup_id_shift = util_logbase2(v->info.subgroup_size),
      };
      uint32_t start = dp_off * 4;
      uint32_t copy_bytes = MIN2(sizeof(params), (v->constlen - dp_off) * 16);
      if (start + copy_bytes / 4 <= ARRAY_SIZE(const_buf)) {
         memcpy(const_buf + start, &params, copy_bytes);
         const_dwords = MAX2(const_dwords, v->constlen * 4);
      }
   }

   uint32_t groups[3] = { groupCountX, groupCountY, groupCountZ };
   uint32_t need = tu5_hw_dispatch_dwords(priv->ssbo_count,
                                          const_dwords ? ((const_dwords + 15u) & ~15u) : 0);
   if (tu_cs_reserve_space(&cmd_buffer->cs, need) != VK_SUCCESS)
      return;

   struct tu5_cs_writer w = {
      .cur = cmd_buffer->cs.cur,
      .end = cmd_buffer->cs.end,
   };
   tu5_hw_emit_dispatch(&w, &priv->prog, ssbos, priv->ssbo_count,
                        const_buf, const_dwords, groups,
                        global_iova(cmd_buffer, seqno_dummy));
   cmd_buffer->cs.cur = w.cur;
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
   table->CreateRenderPass = vk_common_CreateRenderPass;
   table->CreateRenderPass2 = tu5_CreateRenderPass2;
   table->DestroyRenderPass = tu5_DestroyRenderPass;
   table->CreateFramebuffer = tu5_CreateFramebuffer;
   table->DestroyFramebuffer = tu5_DestroyFramebuffer;
   table->CmdBindPipeline = tu5_CmdBindPipeline;
   table->CmdBindDescriptorSets = tu5_CmdBindDescriptorSets;
   table->CmdPushConstants = tu5_CmdPushConstants;
   table->CmdBindVertexBuffers = tu5_CmdBindVertexBuffers;
   table->CmdSetViewport = tu5_CmdSetViewport;
   table->CmdSetScissor = tu5_CmdSetScissor;
   table->CmdBeginRenderPass = vk_common_CmdBeginRenderPass;
   table->CmdBeginRenderPass2 = tu5_CmdBeginRenderPass2;
   table->CmdEndRenderPass = vk_common_CmdEndRenderPass;
   table->CmdEndRenderPass2 = tu5_CmdEndRenderPass2;
   table->CmdPipelineBarrier = vk_common_CmdPipelineBarrier;
   table->CmdPipelineBarrier2 = tu5_CmdPipelineBarrier2;
   table->CmdDispatch = tu5_CmdDispatch;
   table->CmdDraw = tu5_CmdDraw;
}
