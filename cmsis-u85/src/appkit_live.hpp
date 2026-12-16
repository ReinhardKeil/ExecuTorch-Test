// AppKit-E8 live video. Included inside the inference namespace.
constexpr int W = 480, H = 800;
alignas(32) uint8_t camera[W * W * 2] __attribute__((section(".frame")));
alignas(32) uint8_t panel[W * H * 3] __attribute__((section(".face_ram")));
struct Identity {
  float v[128];
  bool valid;
};
Identity people[8];
constexpr unsigned ink = 0x102038, white = 0xffffff, green = 0x42ebbf,
                   gold = 0xffcb50;
void rect(int x, int y, int w, int h, unsigned color) {
  for (int j = std::max(y, 0); j < std::min(y + h, H); ++j)
    for (int i = std::max(x, 0); i < std::min(x + w, W); ++i) {
      auto q = panel + (j * W + i) * 3;
      q[0] = color;
      q[1] = color >> 8;
      q[2] = color >> 16;
    }
}
// Five columns per glyph, least significant bit at the top.
constexpr uint8_t font[][5] = {
    {62, 81, 73, 69, 62},  {0, 66, 127, 64, 0},    {66, 97, 81, 73, 70},
    {33, 65, 69, 75, 49},  {24, 20, 18, 127, 16},  {39, 69, 69, 69, 57},
    {60, 74, 73, 73, 48},  {1, 113, 9, 5, 3},      {54, 73, 73, 73, 54},
    {6, 73, 73, 41, 30},   {126, 17, 17, 17, 126}, {127, 73, 73, 73, 54},
    {62, 65, 65, 65, 34},  {127, 65, 65, 34, 28},  {127, 73, 73, 73, 65},
    {127, 9, 9, 9, 1},     {62, 65, 73, 73, 122},  {127, 8, 8, 8, 127},
    {0, 65, 127, 65, 0},   {32, 64, 65, 63, 1},    {127, 8, 20, 34, 65},
    {127, 64, 64, 64, 64}, {127, 2, 12, 2, 127},   {127, 4, 8, 16, 127},
    {62, 65, 65, 65, 62},  {127, 9, 9, 9, 6},      {62, 65, 81, 33, 94},
    {127, 9, 25, 41, 70},  {70, 73, 73, 73, 49},   {1, 1, 127, 1, 1},
    {63, 64, 64, 64, 63},  {31, 32, 64, 32, 31},   {63, 64, 56, 64, 63},
    {99, 20, 8, 20, 99},   {7, 8, 112, 8, 7},      {97, 81, 73, 69, 67},
    {0, 96, 96, 0, 0},     {8, 8, 8, 8, 8}};
void label(int x, int y, const char* s, unsigned color, int scale = 2) {
  for (; *s; s++, x += 6 * scale) {
    int n = (*s >= '0' && *s <= '9')   ? *s - '0'
            : (*s >= 'A' && *s <= 'Z') ? *s - 'A' + 10
            : *s == '.'                ? 36
            : *s == '-'                ? 37
                                       : -1;
    if (n < 0) continue;
    for (int i = 0; i < 5; i++)
      for (int j = 0; j < 7; j++)
        if (font[n][i] & (1 << j))
          rect(x + i * scale, y + j * scale, scale, scale, color);
  }
}
uint8_t sat(int x) { return std::max(0, std::min(255, x)); }
#include "face_sds.hpp"

void convert(const uint8_t* src) {
  // Sensor is mounted upside down. Reverse pixel order, preserving BGR
  // channels, before the detector and panel consume the same picture.
  auto dst = panel + W * W * 3;
  for (int i = 0; i < W * W; i += 2, src += 4) {
    int u = src[1] - 128, v = src[3] - 128;
    for (int j = 0; j <= 2; j += 2) {
      int y = 298 * (src[j] - 16) + 128;
      dst -= 3;
      dst[0] = sat((y + 516 * u) >> 8);
      dst[1] = sat((y - 100 * u - 208 * v) >> 8);
      dst[2] = sat((y + 409 * v) >> 8);
    }
  }
  for (int y = 0; y < S; y++)
    for (int x = 0; x < S; x++) {
      auto q =
          panel +
          (((2 * y + 1) * W / (2 * S)) * W + (2 * x + 1) * W / (2 * S)) * 3;
      for (int k = 0; k < 3; k++)
        rgb[(y * S + x) * 3 + k] = q[2 - k];
    }
}

bool live(EmbeddedModule& module) {
  auto& in = Driver_vStreamVideoIn;
  auto& out = Driver_vStreamVideoOut;
  auto& stats = face_stats;
  stats.clock = SystemCoreClock;
  stats.stage = 1;
  if (out.Initialize(nullptr) || out.SetBuf(panel, sizeof panel, sizeof panel))
    return false;
  stats.stage = 2;
  if (in.Initialize(nullptr) || in.SetBuf(camera, sizeof camera, sizeof camera))
    return false;
  stats.stage = 3;
  // Always obtain an embedding timing even on an empty scene.
  std::fill_n(crop, 112 * 112 * 3, .5f);
  for (int i = 0; i < 5; i++) {
    if (!run(module, "embed", crop, 112).ok()) return false;
    stats.embed_cycles = face_npu_cycles;
  }
  face_usb_ready = sdsInit(on_sds_error) == SDS_OK;
  Streams usb;
  Face previous[8], current[8];
  int prior = 0, next = 1, slot = 0, selected = 0, old = 0;
  uint32_t start = DWT->CYCCNT;
  uint64_t elapsed = 0, detectTime = 0, embedTime = 0;
  unsigned frames = 0, embeds = 0;
  for (;;) {
    stats.stage = 4;
    bool was_playback = usb.playback;
    usb.begin();
    if (was_playback != usb.playback) prior = selected = 0;
    uint32_t wait_start = DWT->CYCCNT;
    while (!out.GetBlock())
      if (DWT->CYCCNT - wait_start > stats.clock * 3u) return false;
    stats.stage = 5;
    if (usb.playback) {
      show_playback();
    } else {
      if (in.Start(VSTREAM_MODE_SINGLE)) return false;
      const uint8_t* src;
      while (!(src = (const uint8_t*)in.GetBlock()))
        if (DWT->CYCCNT - wait_start > stats.clock * 3u) return false;
      convert(src);
      if (in.ReleaseBlock()) return false;
    }
    for (unsigned k = 0; k < sizeof rgb; ++k)
      pixels[k] = rgb[k] * (1.f / 255.f);
    ResultFrame report{};
    stats.stage = 6;
    int count = detect(module, current);
    if (count < 0) return false;
    detectTime += face_npu_cycles;
    track(current, count, previous, prior, next);
    std::copy_n(current, count, previous);
    prior = count;
    int keys = vioGetSignal(vioJOYup | vioJOYdown | vioJOYleft | vioJOYright |
                            vioJOYselect);
    int press = keys & ~old;
    old = keys;
    if (press & vioJOYleft) slot = (slot + 7) % 8;
    if (press & vioJOYright) slot = (slot + 1) % 8;
    int focus = 0;
    for (int i = 0; i < count; i++)
      if (current[i].track == selected) focus = i;
    if (count) {
      if (press & vioJOYup) focus = (focus + 1) % count;
      if (press & vioJOYdown) focus = (focus + count - 1) % count;
      selected = current[focus].track;
    }
    report.count = count;
    report.focus = count ? selected : 0;
    stats.stage = 7;
    char line[52];
    static int saved_frames = 0;
    for (int i = 0; i < count; i++) {
      Face& f = current[i];
      report.faces[i] = {f, 0, -1.f};
      if (!align_face(f.xy)) continue;
      auto e = run(module, "embed", crop, 112);
      if (!e.ok() || e->size() != 1) return false;
      embedTime += face_npu_cycles;
      embeds++;
      auto t = e->front().toTensor();
      if (t.numel() != 128 || t.scalar_type() != ScalarType::Float)
        return false;
      auto v = t.const_data_ptr<float>();
      float norm = 0;
      for (int k = 0; k < 128; k++) norm += v[k] * v[k];
      if (!(norm > 0)) continue;
      norm = 1 / sqrtf(norm);
      if (i == focus && ((press & vioJOYselect) || (usb.playback && (sdsFlags & 1U)))) {
        sdsFlagsModify(0, 1U);
        report.saved = slot + 1;
        for (int k = 0; k < 128; k++) people[slot].v[k] = v[k] * norm;
        people[slot].valid = true;
        saved_frames = 7;
        stats.gallery_mask |= 1U << slot;
      }
      int id = -1;
      float best = -1;
      for (int n = 0; n < 8; n++)
        if (people[n].valid) {
          float dot = 0;
          for (int k = 0; k < 128; k++) dot += people[n].v[k] * v[k];
          if (dot * norm > best) {
            best = dot * norm;
            id = n;
          }
        }
      report.faces[i].person = best >= .45f ? id + 1 : 0;
      report.faces[i].cosine = best;
      int x = f.left * W / S, y = f.top * W / S, w = (f.right - f.left) * W / S,
          h = (f.bottom - f.top) * W / S;
      unsigned color = i == focus ? gold : green;
      rect(x, y, w, 3, color);
      rect(x, y + h, w, 3, color);
      rect(x, y, 3, h, color);
      rect(x + w, y, 3, h + 3, color);
      if (id < 0)
        snprintf(line, sizeof line, "UNKNOWN  --");
      else if (best < .45f)
        snprintf(line, sizeof line, "UNKNOWN %.2f", best);
      else
        snprintf(line, sizeof line, "PERSON %d %.2f", id + 1, best);
      x = std::max(0, std::min(W - 170, x));
      y = std::max(0, std::min(W - 24, y - 23));
      rect(x, y, 170, 23, ink);
      label(x + 5, y + 4, line, color);
    }
    report.gallery = stats.gallery_mask;
    usb.publish(report);
    rect(0, W, W, H - W, ink);
    snprintf(line, sizeof line, "PERSON %d   %s", slot + 1,
             people[slot].valid ? "ENROLLED" : "EMPTY");
    label(18, 504, line, gold, 3);
    label(18, 550, "LEFT RIGHT   CHOOSE SLOT", white);
    label(18, 578, "UP DOWN      CHOOSE FACE", white);
    label(18, 606, "PRESS        SAVE GOLD FACE", white);
    label(18, 638,
          saved_frames > 0 ? "SAVED"
          : count          ? "READY"
                           : "NO FACE",
          green);
    snprintf(line, sizeof line, "FPS %.1f   FACES %d", stats.fps, count);
    label(18, 674, line, white, 3);
    snprintf(line, sizeof line, "DETECT %.2f MS   EMBED %.2f MS",
             stats.detect_cycles * 1000.f / stats.clock,
             stats.embed_cycles * 1000.f / stats.clock);
    label(18, 724, line, green);
    label(18, 762, usb.playback ? "USB  PLAYBACK  ETHOS-U85"
                   : usb.active() ? "USB  RECORDING  OV5675"
                                  : "OV5675  ISP  ETHOS-U85", white);
    if (saved_frames) --saved_frames;
    stats.stage = 8;
    if (out.ReleaseBlock() || out.Start(VSTREAM_MODE_SINGLE)) return false;
    uint32_t now = DWT->CYCCNT;
    elapsed += uint32_t(now - start);
    start = now;
    frames++;
    stats.slot = slot + 1;
    stats.faces = count;
    stats.frames++;
    if (frames == 20) {
      stats.detect_cycles = detectTime / frames;
      if (embeds) stats.embed_cycles = embedTime / embeds;
      stats.embeds = embeds;
      stats.fps = frames * float(stats.clock) / elapsed;
      frames = embeds = 0;
      elapsed = detectTime = embedTime = 0;
    }
  }
}
