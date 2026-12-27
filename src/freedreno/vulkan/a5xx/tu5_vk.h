/*
 * Copyright © 2026 GREE G0345D mainline Turnip A5xx bring-up
 * SPDX-License-Identifier: MIT
 */

#ifndef TU5_VK_H
#define TU5_VK_H

#include <stdint.h>

struct tu_cmd_buffer;
struct tu_device;
struct u_trace;
struct vk_device_dispatch_table;

void tu5_override_device_entrypoints(struct vk_device_dispatch_table *table);
void tu5_trace_record_ts(struct u_trace *ut, void *cs, void *timestamps,
                         uint64_t ts_offset_B, uint32_t flags);
void tu5_cmd_buffer_reset_priv(struct tu_cmd_buffer *cmd_buffer);
void tu5_cmd_buffer_destroy_priv(struct tu_cmd_buffer *cmd_buffer);
void tu5_device_cleanup(struct tu_device *dev);

#endif /* TU5_VK_H */
