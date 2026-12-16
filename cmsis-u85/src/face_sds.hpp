// Arm SDS streams. One frame in flight, with the same timestamp on both streams.
struct ResultFace {
  Face face;
  uint32_t person;  // 0 = unknown, 1..8 = gallery slot
  float cosine;
};
struct ResultFrame {
  uint32_t count, gallery, saved, focus;
  ResultFace faces[8];
};
static_assert(sizeof(ResultFace) == 72 && sizeof(ResultFrame) == 592);
alignas(32) uint8_t rgb[S * S * 3];
alignas(32) uint8_t image_queue[208 * 1024], result_queue[1536];
volatile bool stream_error;
void on_sds_error(sdsId_t, uint32_t event) {
  if (event & SDS_EVENT_ERROR_IO) stream_error = true;
}

struct Streams {
  sdsId_t input = nullptr, result = nullptr;
  bool playback = false;
  uint32_t timestamp = 0;
  bool active() const { return input && result; }
  void close() {
    if (input) sdsClose(input);
    if (result) sdsClose(result);
    input = result = nullptr;
    playback = false;
    sdsFlagsModify(0, SDS_FLAG_START | 1U);
  }
  void begin() {
    if (!face_usb_ready) return;
    if (sdsExchange() != SDS_OK || stream_error) {
      close();
      stream_error = false;
      return;
    }
    const auto flags = sdsFlags;
    constexpr uint32_t required = SDS_FLAG_ALIVE | SDS_FLAG_START;
    if ((flags & required) != required) {
      if (active()) close();
      return;
    }
    if (!active()) {
      playback = flags & SDS_FLAG_PLAYBACK;
      input = sdsOpen("FaceInput", playback ? sdsModeRead : sdsModeWrite,
                      image_queue, sizeof image_queue);
      if (input)
        result = sdsOpen("FaceResults", sdsModeWrite, result_queue, sizeof result_queue);
      if (!active()) { close(); return; }
    }
    if (playback) {
      auto start = osKernelGetTickCount();
      for (;;) {
        int n = sdsRead(input, &timestamp, rgb, sizeof rgb);
        if (n == sizeof rgb) break;
        if (n != SDS_NO_DATA || stream_error ||
            osKernelGetTickCount() - start > 4000) {
          close();
          return;
        }
        osDelay(1);
      }
    } else {
      timestamp = osKernelGetTickCount();
    }
  }
  void publish(const ResultFrame& frame) {
    if (!active()) return;
    if ((!playback && sdsWrite(input, timestamp, rgb, sizeof rgb) != sizeof rgb) ||
        sdsWrite(result, timestamp, &frame, sizeof frame) != sizeof frame)
      close();
  }
};

void show_playback() {
  for (int y = 0; y < W; ++y)
    for (int x = 0; x < W; ++x) {
      auto src = rgb + ((y * S / W) * S + x * S / W) * 3;
      auto dst = panel + (y * W + x) * 3;
      for (int c = 0; c < 3; ++c) dst[c] = src[2 - c];
    }
}
