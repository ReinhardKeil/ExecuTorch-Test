# Face recognition on Ethos-U85

## Alif AppKit-E8

Select **AppKit-E8** in the CMSIS solution. This target uses GCC, the
Ensemble 2.3.0 M55_HP board layer and an Ethos-U85-256. Connect the OV5675
at J9 and the ILI9806E panel at J15. The pack's [board notes](board/AppKit-E8/README.md)
describe the HP debug stub and switch settings. The live application needs
no serial connection. UART4 diagnostics use SW4 in the U4 position.

The ISP outputs 480 x 480 YUYV. The CPU rotates the image 180 degrees for
the mounted sensor, converts it to the panel's BGR888
layout and resamples the same picture to 256 x 256 for detection. A
single-shot capture prevents the next DMA transfer from overwriting the
picture during inference. The upper 480 rows show the picture and labels.
The lower part of the panel shows enrollment status and timing.

| Joystick | Action |
| --- | --- |
| Left or right | Select PERSON 1 through PERSON 8 |
| Up or down | Cycle the gold selection among visible face tracks |
| Press | Save the gold face to the selected slot, replacing its prior enrollment |

Each slot holds one normalized embedding in RAM. Reset clears all slots.
The display shows UNKNOWN for a best cosine below 0.45, or dashes when
there is no gallery. PERSON numbers are the display names. Enrollment
does not save photographs.

The M55 cycle counter measures from the Ethos-U driver's inference-begin
callback to the first instruction sequence of the NPU interrupt handler.
This interval includes dispatch and interrupt latency and excludes CPU
preprocessing, boundary conversions and matching. The timing display updates every
20 completed frames. FPS includes camera wait, inference, rendering and
display submission. Embedding time is per face. Until the first live
face, the displayed embedding time comes from the last of five warm-up
calls on a constant crop. Inspect `face_stats` for the clock, sample
counts, timings and frame counter.

### Measured on the AppKit-E8

GCC size optimization, 400 MHz M55_HP, single-shot OV5675 capture and
ILI9806E output. The network timings below come from a 20-frame window with 20 embedding calls.

| Measurement | Result |
| --- | ---: |
| YOLO26n, mean per frame | 2,374,280 cycles / 5.94 ms |
| MobileFaceNet, mean per crop | 1,357,201 cycles / 3.39 ms |
| End-to-end throughput, 20 embeddings in 20 frames | 4.52 fps |
| End-to-end throughput, no faces in 20 frames | 5.28 fps |

### Build and load

**This memory layout uses the last 512 KiB of the HE partition and the
user MRAM area.** Do not load it on a board that needs those contents.
With the HP debug stub installed, select AppKit-E8, build and use
**Load & Debug** with J-Link. Continue from main. A system reset reloads
the model from MRAM. Rebuild after replacing `ai_layer/Faces.pte` so
the assembler includes the new bytes.

| Address | Contents |
| --- | --- |
| 0x80180000 | First 512 KiB of Faces.pte |
| 0x80200000 | M55_HP vectors, code and initialized data within 512 KiB |
| 0x80280000 | Remaining 3,050,464 model bytes |
| 0x02000000 | SRAM0 panel buffer, detector input and ExecuTorch pools |
| 0x02400000 | SRAM1 contiguous model, camera and crop |

[model.S](board/AppKit-E8/model.S) embeds the same two-method PTE as the
FVP. GCC startup copies the two portions into adjacent SRAM1 addresses.
The NPU reads commands and constants over the SRAM interface. The linked
image uses 3,937,280 bytes in SRAM0 and 4,186,080 bytes in SRAM1.
The latter leaves just 8,224 bytes, so check the linker report after
changing models or frame sizes.

The GCC ISP archive links unused
sensor-registry wrappers. `isp_compat.c` rejects these calls and counts
any use in `unsupported_sensor_calls`. The actual OV5675 path uses the
pack's CPI, ISP and sensor drivers.

## Corstone-320 regression test

The [CMSIS solution](cmsis-u85.csolution.yml) runs a single
[ExecuTorch program](ai_layer/Faces.pte) with two named methods on the
Ethos-U85-256. The generated AI layer and the test input are included.
Open the solution in Keil Studio, select **SSE-320-U85**, build and run.
UART0 writes `face-results.txt` in the simulator working directory. Each run
overwrites it. The [measured transcript](face-results.txt) ends in
`Test_result: PASS` when all six detections have the expected identities
and the three track IDs survive the shift.

![Two FVP frames with recognized people, track IDs, cosine scores and five landmarks](fvp-results.png)

## Inference and test

* `detect` accepts one 256 x 256 RGB image with NHWC layout and float values
  in [0, 1]. YOLO26n's one-to-one head produces 1,344 sets of four box
  distances, a sigmoid score and ten landmark offsets at strides 8, 16 and
  32. The export drops visibility logits. The M85 decodes anchors above
  0.30 confidence and associates boxes with the previous frame by greedy
  one-to-one IoU above 0.35. This two-frame test supports up to eight faces.
* The CPU fits a rotation, translation and uniform scale to the two eyes,
  nose and mouth corners. It bilinearly samples the original RGB image at
  the inverse transform to make a 112 x 112 aligned face.
* `embed` runs MobileFaceNet once per crop. The CPU compares the normalized
  128-vector with the enrolled centroids by cosine similarity. The demo
  uses 0.45 as a fixed acceptance threshold. Recalibrate for a new gallery.
* [demo.py](../model/face/demo.py) composites LFW funneled photo 1 of
  each subject. Enrollment averages normalized vectors from separate
  photos 2 through 6 that pass the enrollment confidence gate. Frame 1 rolls
  the composite four pixels right. Only the test assertions use expected
  positions. Tracking does not use identity labels. This checks short
  motion, without testing occlusion or long-term reidentification.
* [plot_results.py](../model/face/plot_results.py) overlays the recorded
  coordinates on the exact bytes in `src/sample.h`. The FVP runs headless.

## LFW verification

| Host pipeline | Correct pairs | Accuracy | Fold SD | Images below 0.30 |
| --- | ---: | ---: | ---: | ---: |
| Float | 5,767 / 6,000 | 96.12% | 1.02 pp | 1 |
| Int8 PT2E | 5,762 / 6,000 | 96.03% | 0.99 pp | 3 |

<details>
<summary>Cosine thresholds and correct pairs by fold</summary>

| Method | Fold | Threshold | Correct out of 600 |
| --- | ---: | ---: | ---: |
| float | 1 | 0.27 | 581 |
| float | 2 | 0.275 | 567 |
| float | 3 | 0.275 | 571 |
| float | 4 | 0.275 | 577 |
| float | 5 | 0.27 | 574 |
| float | 6 | 0.275 | 578 |
| float | 7 | 0.27 | 571 |
| float | 8 | 0.275 | 590 |
| float | 9 | 0.27 | 579 |
| float | 10 | 0.275 | 579 |
| int8 | 1 | 0.28 | 579 |
| int8 | 2 | 0.28 | 571 |
| int8 | 3 | 0.28 | 564 |
| int8 | 4 | 0.28 | 571 |
| int8 | 5 | 0.28 | 579 |
| int8 | 6 | 0.28 | 579 |
| int8 | 7 | 0.28 | 576 |
| int8 | 8 | 0.28 | 587 |
| int8 | 9 | 0.28 | 577 |
| int8 | 10 | 0.28 | 579 |

</details>

Run the commands below from the repository root with Python 3.13 and the
template environment activated. Clear any inherited Python package paths
that override the environment. The data fetcher verifies SHA-256 checksums
and stores LFW under the ignored `test-logs/` directory.

```sh
python model_conversion/setup_venv.py
# Activate .venv (Windows PowerShell: .venv/Scripts/Activate.ps1)
python -m pip install ultralytics==8.4.240 opencv-python==5.1.0.95 matplotlib
python model/face/fetch_lfw.py
python model/face/export.py
python model/face/evaluate.py float
python model/face/evaluate.py int8
python model/face/demo.py
```

The two evaluations process all 7,701 distinct images in the 6,000 pairs.
Each image uses its highest-scoring face, including low-confidence cases.
The score is cosine similarity without mirrored augmentation. For each of
ten folds, the other nine select the best threshold in steps of 0.005.
Each test fold contains 300 matched and 300 mismatched pairs. The int8
check uses the exported PT2E quantize/dequantize graphs on the host. For
throughput it adjusts the batch dimension of attention reshapes to eight.
On eight examples the batched and single-image detector tensors agreed
exactly and corresponding embedding cosines were 1.0000. Only the FVP demo
runs Vela command streams. Calibration uses a fixed random sample of 64
images outside the verification pairs, with each face aligned by the
float detector.

## Rebuild and replay

```sh
cbuild setup cmsis-u85/cmsis-u85.csolution.yml --active SSE-320-U85 --packs
python model_conversion/create_ai_layer.py cmsis-u85/cmsis-u85.cbuild-mlops.yml
cbuild cmsis-u85/cmsis-u85.csolution.yml --active SSE-320-U85
cd cmsis-u85
FVP_Corstone_SSE-320 -f board/Corstone-320/fvp_config.txt --simlimit 60 -a out/cmsis-u85/SSE-320-U85/Debug/cmsis-u85.elf
cd ..
python model/face/plot_results.py
```

The [generated report](ai_layer/Faces_REPORT.md) lists 188 detector and
51 embedder operators on the NPU. ExecuTorch performs boundary quantization
and dequantization on the CPU. The FVP uses fast functional simulation.
Its runtime is unsuitable for estimating board latency.

## AppKit-E8 sizing

| GCC FVP build | Bytes |
| --- | ---: |
| Two-method PTE, included in read-only total | 3,574,752 |
| Code, constants and initialized data | 4,052,130 |
| RAM including heap, stack, input and both pools | 4,113,838 |
| Persistent method pool | 2,097,152 |
| Shared temporary pool | 786,432 |

The [E8](https://alifsemi.com/ensemble-e8-series/) has a 256-MAC U85,
5.5 MB MRAM and 8 MB bulk SRAM plus tightly coupled RAM. The totals fit
these nominal capacities. The FVP places the model in DDR because its
boot SRAM is only 2 MiB. These figures apply to the FVP target only. The AppKit
target uses the separate memory layout described above.

## SDS over J2 on AppKit-E8

Connect the USB device socket J2 to the host before resetting the board. Leave J-Link on its own cable. The AppKit-E8 GCC target includes RTX5, Arm SDS 3.1 and MDK USB. J2 exposes the SDSIO custom bulk interface (C251:8007, WinUSB on Windows). If USB setup times out the camera continues to work. Connect J2 and reset to retry. Reset clears the eight RAM-only gallery entries.

Run these commands from the repository root in a Python environment. On macOS install libusb first with `brew install libusb`. The helper is an SDSIO server, so close other SDSIO servers before using it. Each run needs a fresh output directory.

```sh
python -m pip install libusb1 opencv-python
python cmsis-u85/tools/face_usb.py test-logs/camera --frames 30
python cmsis-u85/tools/face_usb.py test-logs/replay --play test-logs/camera/FaceInput.0.sds
python cmsis-u85/tools/face_usb.py test-logs/movie --play clip.mp4 --fps 5 --enrol 5
```

The camera recording contains upright 256 × 256 RGB888 detector inputs before division by 255, without overlays. Video is center-cropped to a square, sampled at up to the requested rate, resized and saved as the same input stream. Playback processes frames in order at board speed, retaining source timestamps. During playback the camera is bypassed. The panel shows USB PLAYBACK and the joystick works normally. Optional `--enrol N` sends SDS user flag A after the first result with a face at or after frame N. The board saves the next valid gold face to the selected slot, overwriting that slot just like a center press. Omit the option for manual enrollment. Playback ends at EOF and returns to the camera.

Each SDS block starts with a little-endian uint32 timestamp in milliseconds and uint32 payload size. `FaceResults.0.sds` pairs with the input by timestamp. Its 592-byte payload contains four uint32 values (face count, gallery bit mask, saved slot or 0, focused track or 0), followed by eight slots. Each slot contains 15 float32 values (left, top, right, bottom, five x/y landmarks in detector pixels, confidence), int32 track, uint32 person (0 unknown) and float32 cosine. Only the first count slots are valid. `results.jsonl` is the decoded board output. These files contain face images and results. Keep them private.

### Playback demonstration

The Windows J2 run used the [short Hamilton sample](https://github.com/ageitgey/face_recognition/blob/master/examples/short_hamilton_clip.mp4). With a fresh gallery, run the following from the repository root.

```sh
python cmsis-u85/tools/face_usb.py test-logs/show --play short_hamilton_clip.mp4 --fps 5 --enrol 17
python cmsis-u85/tools/face_preview.py test-logs/show 17 18 19
python cmsis-u85/tools/face_usb.py test-logs/check --play test-logs/show/FaceInput.0.sds --frames 20
```

The board returned 46 results. Track 12 was unknown at 3.203 s, saved to slot 1 at 3.403 s and matched at 0.824 at 3.604 s. The second pass matched the saved frame at 1.000 without another enrollment. The preview plots the recorded RGB data with the returned boxes and identities. The single-frame decision at 0.45 can miss the same face when the pose changes and can match more than one face to one slot. A separate 12-frame camera recording with no detected faces produced byte-identical result streams on replay.

## Sources

* [AMMIROSOH YOLO26n-face](https://huggingface.co/ammirosoh/yolo26n-face/blob/main/best.pt)
  is stored as `model/face/yolo26n-face.pt`.
* [MobileFaceNet v1.0](https://github.com/foamliu/MobileFaceNet/releases/tag/v1.0)
  supplies `mobilefacenet.pt`. The inference subset of
  [the architecture](https://github.com/foamliu/MobileFaceNet/blob/master/mobilefacenet.py)
  is adapted under [Apache-2.0](../model/face/LICENSE-MobileFaceNet).
* Labeled Faces in the Wild,
  Huang, Ramesh, Berg and Learned-Miller. The fetcher uses the
  [scikit-learn mirrors](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py).

Checkpoint hashes are enforced in [models.py](../model/face/models.py).
Review upstream model, Ultralytics and image terms before redistribution.
