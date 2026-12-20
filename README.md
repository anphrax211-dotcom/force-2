# force-2

YOLO object detection on ONNX Runtime, in C++17, with a test harness that runs
a model over a video file.

| File | Contents |
| --- | --- |
| `src/types.hpp` | `Detection`: class id, confidence, box and center in frame pixels |
| `src/detector.hpp`, `src/detector.cpp` | `OnnxDetector`: model loading, letterbox preprocessing, decoding, NMS, target selection, timing |
| `src/test_detector.cpp` | Test harness: video in, annotated video and per-frame stats out |

## Requirements

- CMake 3.20+ and a C++17 compiler (Visual Studio 2019+ on Windows).
- ONNX Runtime 1.13 or later (tested with 1.32). Download a release from
  [github.com/microsoft/onnxruntime/releases](https://github.com/microsoft/onnxruntime/releases):
  `onnxruntime-win-x64-gpu-<version>.zip` for CUDA, `onnxruntime-win-x64-<version>.zip`
  for the CPU only. Extract it anywhere. CUDA also needs the CUDA and cuDNN
  versions that ONNX Runtime's CUDA execution provider page lists for that release,
  with their DLLs on `PATH`.
- OpenCV (core, imgproc, dnn, videoio) and spdlog. `vcpkg.json` lists both, and
  vcpkg installs them during configure. If spdlog is not found, CMake fetches it.

## Model

Any Ultralytics-style detection export (YOLOv8, YOLO11 and alike) in float32 with
no NMS in the graph, which is what the default export gives:

```
yolo export model=yolov8n.pt format=onnx
```

The output can be `[1, 4 + classes, 8400]` (the Ultralytics default) or
`[1, 8400, 4 + classes]`. Class names come from the model's metadata, from a
names file (`OnnxDetector::load_class_names`, one name per line), or from the
constructor.

## Build

```powershell
cmake -B build -S . `
  -DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake `
  -DONNXRUNTIME_ROOT=C:/libs/onnxruntime-win-x64-gpu-1.32.0
cmake --build build --config Release
.\build\Release\test_detector.exe yolov8n.onnx input.mp4
```

`ONNXRUNTIME_ROOT` can also be set as an environment variable. The build copies
the ONNX Runtime DLLs next to `test_detector.exe`. Only `onnxruntime.lib` is
linked: ONNX Runtime loads the CUDA provider DLL itself when CUDA is requested,
so the same build runs on machines without CUDA.

## Using the detector

```cpp
#include "detector.hpp"

OnnxDetector detector("yolov8n.onnx", 0.25f, 0.45f, 640, "cuda");

std::vector<Detection> detections = detector.infer(frame);  // most confident first
std::optional<Detection> target = OnnxDetector::select_target(
    detections, cv::Point(frame.cols / 2, frame.rows / 2), 200);
double ms = detector.get_avg_inference_ms();  // last 60 frames
```

- `"cuda"` falls back to the CPU, with a warning, when the CUDA provider is
  missing or fails to start. `provider()` reports what is in use.
- A model with a fixed input size overrides `input_size`, with a warning.
- The constructor throws `std::runtime_error` when the model cannot be loaded or
  is not a supported YOLO model, and `std::invalid_argument` for bad arguments.
  `infer()` logs ONNX Runtime and OpenCV errors and returns an empty vector.
- NMS is per class, as in Ultralytics: boxes of different classes do not
  suppress each other.
- Timings cover preprocessing, inference and postprocessing. The constructor
  runs one warm-up inference, which is not counted.
- An `OnnxDetector` is not thread-safe: use one per thread.

## Test harness

```
test_detector <model.onnx> <video> [options]
```

| Option | Default |
| --- | --- |
| `--conf <float>` | 0.25 |
| `--iou <float>` | 0.45 |
| `--size <int>` | 640 |
| `--device <cuda\|cpu>` | cuda |
| `--names <file>` | names from the model |
| `--max-distance <px>` | half the shorter frame side |
| `--max-frames <n>` | the whole video |
| `--output <path>` | `reports/test_detector_output.mp4` |

For each frame it prints the inference time, the detection count and the
selected target's center (the detection nearest the frame center, within
`--max-distance`). At the end it prints the average inference time and the share
of frames with a target. The output video shows every detection in green, the
target in red and the selection radius in yellow.

The writer tries the `mp4v` codec, then H.264. If neither is available in your
OpenCV build, install OpenCV with FFmpeg (`"features": ["ffmpeg"]` on `opencv4`
in `vcpkg.json`).
