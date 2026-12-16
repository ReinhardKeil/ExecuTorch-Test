// Copyright 2026 Arm Limited and/or its affiliates.
// SPDX-License-Identifier: Apache-2.0
//
// Headless ExecuTorch runner for an Ethos-U application. Loads the .pte
// embedded by the AI layer, then detects and identifies faces across frames.
// Built entirely from the PyTorch::ExecuTorch pack's runtime + operator
// components; the board layer provides main(), stdout and the Ethos-U driver
// init and then calls app_main.
//
// EmbeddedModule (arm_embedded_module.hpp) manages program loading, method
// memory and execution, like ExecuTorch's Module class does on POSIX hosts.

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "Faces_pte.h"
#include "arm_embedded_module.hpp"
#ifdef FACE_APPKIT
#define APP_POOL_SECTION ".face_ram"
#define APP_METHOD_POOL_SIZE (1248 * 1024)
#define APP_TEMP_POOL_SIZE (704 * 1024)
#define FAST_BUFFER __attribute__((section(".frame")))
extern "C" {
#include "RTE_Components.h"
#include CMSIS_device_header
#include "cmsis_vio.h"
#include "cmsis_os2.h"
#include "sds.h"
volatile bool face_usb_ready;
#include "cmsis_vstream.h"
extern vStreamDriver_t Driver_vStreamVideoIn, Driver_vStreamVideoOut;
extern const unsigned char appkit_model[], appkit_model_end[];
extern volatile uint32_t face_npu_cycles;
volatile struct FaceStats {
  uint32_t stage, clock, frames, faces, detect_cycles, embed_cycles, embeds;
  float fps;
  uint32_t slot, gallery_mask;
} face_stats;
}
#else
#define FAST_BUFFER
#include "sample.h"
#endif

#define APP_STRINGIFY_IMPL(value) #value
#define APP_STRINGIFY(value) APP_STRINGIFY_IMPL(value)

#if defined(ETHOSU55)
#define APP_ETHOS_U_NAME "Ethos-U55"
#elif defined(ETHOSU65)
#define APP_ETHOS_U_NAME "Ethos-U65"
#elif defined(ETHOSU85)
#define APP_ETHOS_U_NAME "Ethos-U85"
#else
#error "Unknown Ethos-U configuration"
#endif

#ifdef ETHOSU_MACS
#define APP_ETHOS_U_CONFIG APP_ETHOS_U_NAME "-" APP_STRINGIFY(ETHOSU_MACS)
#else
#define APP_ETHOS_U_CONFIG APP_ETHOS_U_NAME
#endif

using arm::embedded::EmbeddedModule;
using executorch::aten::DimOrderType;
using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::extension::BufferDataLoader;
using executorch::runtime::EValue;
using executorch::runtime::MemoryAllocator;

namespace {

// Both methods remain loaded. Scratch space is reused between calls.
// A board port can set APP_POOL_SECTION to place the pools in NPU-visible RAM.
#ifndef APP_METHOD_POOL_SIZE
#define APP_METHOD_POOL_SIZE (2 * 1024 * 1024)
#endif
#ifndef APP_TEMP_POOL_SIZE
#define APP_TEMP_POOL_SIZE (768 * 1024)  // Ethos-U scratch is drawn from here.
#endif
#ifdef APP_POOL_SECTION
#define APP_POOL_ATTRIBUTES __attribute__((section(APP_POOL_SECTION)))
#else
#define APP_POOL_ATTRIBUTES
#endif

constexpr size_t kMethodPoolSize = APP_METHOD_POOL_SIZE;
constexpr size_t kTempPoolSize = APP_TEMP_POOL_SIZE;

alignas(16) uint8_t g_method_pool[kMethodPoolSize] APP_POOL_ATTRIBUTES;
alignas(16) uint8_t g_temp_pool[kTempPoolSize] APP_POOL_ATTRIBUTES;

constexpr int S = 256, N = 32 * 32 + 16 * 16 + 8 * 8;
alignas(32) float pixels[S * S * 3] APP_POOL_ATTRIBUTES;
alignas(32) float crop[112 * 112 * 3] FAST_BUFFER;
struct Face {
  float left, top, right, bottom, xy[10], confidence;
  int track;
};
#ifndef FACE_APPKIT
const char* names[] = {"George W Bush", "Colin Powell", "Tony Blair",
                       "unknown"};
#endif

auto run(EmbeddedModule& module, const char* method, float* data, int side) {
  SizesType shape[] = {1, side, side, 3};
  DimOrderType order[] = {0, 1, 2, 3};
  TensorImpl impl(ScalarType::Float, 4, shape, data, order);
  return module.execute(method, EValue(Tensor(&impl)));
}

float pixel(int x, int y, int c) {
  return x >= 0 && x < S && y >= 0 && y < S ? pixels[(y * S + x) * 3 + c] : 0;
}

// Solve the inverse similarity transform for all five correspondences.
bool align_face(const float* p) {
  constexpr float t[] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f,
                         71.7366f, 41.5493f, 92.3655f, 70.7299f, 92.2041f};
  float u = 0, v = 0, x = 0, y = 0;
  for (int i = 0; i < 10; i += 2) {
    u += t[i] / 5;
    v += t[i + 1] / 5;
    x += p[i] / 5;
    y += p[i + 1] / 5;
  }
  float a = 0, b = 0, d = 0;
  for (int i = 0; i < 10; i += 2) {
    float r = t[i] - u, s = t[i + 1] - v;
    a += r * (p[i] - x) + s * (p[i + 1] - y);
    b += r * (p[i + 1] - y) - s * (p[i] - x);
    d += r * r + s * s;
  }
  a /= d;
  b /= d;
  if (!(a * a + b * b > 0.01f)) return false;
  for (int j = 0; j < 112; j++)
    for (int i = 0; i < 112; i++) {
      float fx = x + a * (i - u) - b * (j - v),
            fy = y + b * (i - u) + a * (j - v);
      int ix = floorf(fx), iy = floorf(fy);
      fx -= ix;
      fy -= iy;
      for (int c = 0; c < 3; c++)
        crop[(j * 112 + i) * 3 + c] = (1 - fy) * ((1 - fx) * pixel(ix, iy, c) +
                                                  fx * pixel(ix + 1, iy, c)) +
                                      fy * ((1 - fx) * pixel(ix, iy + 1, c) +
                                            fx * pixel(ix + 1, iy + 1, c));
    }
  return true;
}

float overlap(const Face& a, const Face& b) {
  float w = std::min(a.right, b.right) - std::max(a.left, b.left);
  float h = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
  if (w <= 0 || h <= 0) return 0;
  return w * h /
         ((a.right - a.left) * (a.bottom - a.top) +
          (b.right - b.left) * (b.bottom - b.top) - w * h);
}

int detect(EmbeddedModule& module, Face* current) {
  auto result = run(module, "detect", pixels, S);
  if (!result.ok() || result->size() != 3) return -1;
  int count = 0;
  const int lengths[] = {4 * N, N, 10 * N};
  for (int i = 0; i < 3; i++) {
    auto t = (*result)[i].toTensor();
    if (t.scalar_type() != ScalarType::Float || t.numel() != lengths[i])
      return -1;
  }
  const float* boxes = (*result)[0].toTensor().const_data_ptr<float>();
  const float* scores = (*result)[1].toTensor().const_data_ptr<float>();
  const float* points = (*result)[2].toTensor().const_data_ptr<float>();
  for (int i = 0; i < N; i++) {
    if (scores[i] < .30f) continue;
    if (count == 8) break;
    int k = i, stride = 8;
    while (k >= (S / stride) * (S / stride)) {
      k -= (S / stride) * (S / stride);
      stride *= 2;
    }
    float x = (k % (S / stride) + .5f) * stride,
          y = (k / (S / stride) + .5f) * stride;
    const float* q = boxes + 4 * i;
    Face& f = current[count++];
    f = {x - stride * q[0],
         y - stride * q[1],
         x + stride * q[2],
         y + stride * q[3],
         {},
         scores[i],
         0};
    for (int j = 0; j < 10; j++)
      f.xy[j] = (j % 2 ? y : x) + stride * points[10 * i + j];
  }

  return count;
}
void track(Face* current, int count, const Face* previous, int prior,
           int& next) {
  bool used[8] = {};

  for (int i = 0; i < count; i++) {
    Face& f = current[i];
    int match = -1;
    float best = .35f;
    for (int j = 0; j < prior; j++) {
      float io = overlap(f, previous[j]);
      if (!used[j] && io > best) {
        best = io;
        match = j;
      }
    }
    if (match >= 0) {
      used[match] = true;
      f.track = previous[match].track;
    } else
      f.track = next++;
  }
}
#ifdef FACE_APPKIT
#include "appkit_live.hpp"
#else
bool test(EmbeddedModule& module) {
  Face previous[8], current[8];
  int prior = 0, next = 1, ids[3] = {};
  for (int frame = 0; frame < 2; frame++) {
    for (int y = 0; y < S; y++)
      for (int x = 0; x < S; x++)
        for (int c = 0; c < 3; c++)
          pixels[(y * S + x) * 3 + c] =
              scene[(y * S + (x + S - frame * 4) % S) * 3 + c] / 255.f;
    int count = detect(module, current);
    if (count < 0) return false;
    track(current, count, previous, prior, next);
    int seen = 0;
    for (int i = 0; i < count; i++) {
      Face& f = current[i];
      float best;
      if (!align_face(f.xy)) return false;
      auto e = run(module, "embed", crop, 112);
      if (!e.ok() || e->size() != 1) return false;
      auto t = e->front().toTensor();
      if (t.numel() != 128 || t.scalar_type() != ScalarType::Float)
        return false;
      auto vector = t.const_data_ptr<float>();
      float norm = 0;
      for (int j = 0; j < 128; j++) norm += vector[j] * vector[j];
      if (!(norm > 0)) return false;
      int label = 3;
      best = -1.f;
      for (int j = 0; j < 3; j++) {
        float dot = 0;
        for (int k = 0; k < 128; k++) dot += vector[k] * gallery[j][k];
        dot /= sqrtf(norm);
        if (dot > best) {
          label = j;
          best = dot;
        }
      }
      if (best <= .45f) label = 3;
      printf(
          "frame %d track %d box %.0f %.0f %.0f %.0f score %.3f %s cosine "
          "%.3f\n",
          frame, f.track, f.left, f.top, f.right, f.bottom, f.confidence,
          names[label], best);
      printf("points %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n",
             f.xy[0], f.xy[1], f.xy[2], f.xy[3], f.xy[4], f.xy[5], f.xy[6],
             f.xy[7], f.xy[8], f.xy[9]);
      // Only the test oracle uses position. Classification uses cosine alone.
      int expected = f.top > 110 ? 2 : (f.left > 110 ? 1 : 0);
      if (label != expected || (frame && ids[label] != f.track)) return false;
      ids[label] = f.track;
      seen |= 1 << label;
    }
    if (count != 3 || seen != 7) return false;
    prior = count;
    std::copy(current, current + count, previous);
  }
  return true;
}
#endif
}  // namespace
extern "C" int app_main(void) {
  executorch::runtime::runtime_init();
#ifdef FACE_APPKIT
  const auto* program = appkit_model;
  const unsigned long bytes =
      uintptr_t(appkit_model_end) - uintptr_t(appkit_model);
#else
  const auto* program = Faces_pte;
  const unsigned long bytes = Faces_pte_size;
#endif

  printf("ExecuTorch %s application: %lu byte program\n", APP_ETHOS_U_CONFIG,
         bytes);

  EmbeddedModule module(
      program, bytes, std::make_unique<BufferDataLoader>(program, bytes),
      std::make_unique<MemoryAllocator>(kMethodPoolSize, g_method_pool),
      std::make_unique<MemoryAllocator>(kTempPoolSize, g_temp_pool));

#ifdef FACE_APPKIT
  bool ok = live(module);
  printf("Video stopped at stage %lu\n", (unsigned long)face_stats.stage);
#else
  bool ok = test(module);
#endif
  printf("Test_result: %s\n", ok ? "PASS" : "FAIL");
  fflush(stdout);
  putchar(4);
  fflush(stdout);
  return ok ? 0 : 1;
}
