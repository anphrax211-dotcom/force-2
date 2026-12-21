# force-2

YOLO object detection on ONNX Runtime, in C++17, with a test harness that runs
a model over a video file.

| File | Contents |
| --- | --- |
| `src/types.hpp` | `Detection`: class id, confidence, box and center in frame pixels |
| `src/detection_params.hpp`, `src/detection_params.cpp` | `DetectionParams` and `ClassFilter`: thresholds and target classes per `infer()` call |
| `src/detector.hpp`, `src/detector.cpp` | `OnnxDetector`: model loading, letterbox preprocessing, decoding, class filtering, NMS, target selection, timing |
| `src/model_registry.hpp`, `src/model_registry.cpp` | `models.json` and `presets.json` loaders |
| `src/model_switcher.hpp`, `src/model_switcher.cpp` | `ModelSwitcher`: builds models on a worker thread, hands them over between frames |
| `src/test_detector.cpp` | Test harness: video in, annotated video and per-frame stats out; model and preset switches mid-video |

## Requirements

- CMake 3.20+ and a C++17 compiler (Visual Studio 2019+ on Windows).
- ONNX Runtime 1.13 or later (tested with 1.32 and 1.24.4). Download a release from
  [github.com/microsoft/onnxruntime/releases](https://github.com/microsoft/onnxruntime/releases):
  `onnxruntime-win-x64-gpu-<version>.zip` for CUDA, `onnxruntime-win-x64-<version>.zip`
  for the CPU only. Extract it anywhere. CUDA also needs the CUDA and cuDNN
  versions that ONNX Runtime's CUDA execution provider page lists for that release,
  with their DLLs on `PATH`.
- For DirectML (any DirectX 12 GPU on Windows: AMD, Intel or NVIDIA), the
  `Microsoft.ML.OnnxRuntime.DirectML` NuGet package instead. 1.24.4 is the last
  version published. A `.nupkg` is a zip file: put
  `build/native/include/*` in an `include` folder and
  `runtimes/win-x64/native/*` in a `lib` folder, and point `ONNXRUNTIME_ROOT`
  at their parent. It also needs `DirectML.dll` from the `Microsoft.AI.DirectML`
  package (`bin/x64-win/DirectML.dll`, the version the ONNX Runtime package
  lists) in that `lib` folder, so the build copies it next to the executable.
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

The constructor's warm-up inference settles the class count, also for models
whose output shape is dynamic, so `get_class_count()` and `class_names()` are
final once the constructor returns. A model whose output has no class scores
fails there, not at the first frame.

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
so the same build runs on machines without CUDA. A DirectML build of ONNX
Runtime also runs on machines without a suitable GPU, on the CPU.

## Using the detector

```cpp
#include "detector.hpp"

OnnxDetector detector("yolov8n.onnx", 0.25f, 0.45f, 640, "cuda");

std::vector<Detection> detections = detector.infer(frame);  // most confident first
std::optional<Detection> target = OnnxDetector::select_target(
    detections, cv::Point(frame.cols / 2, frame.rows / 2), 200);
double ms = detector.get_avg_inference_ms();  // last 60 frames

// Per-call settings: thresholds and the classes to report.
DetectionParams params;
params.conf_threshold = 0.4f;
params.classes = ClassFilter({0, 2});  // ClassFilter() reports every class
detections = detector.infer(frame, params);
```

- The device is `"cuda"` (NVIDIA), `"dml"` (DirectML) or `"cpu"`. `"cuda"`
  and `"dml"` fall back to the CPU, with a warning, when the ONNX Runtime build
  lacks their provider or it fails to start. `provider()` reports what is in
  use, and `OnnxDetector::device_available(device)` whether the build has the
  device's provider at all.
- `"dml"` asks DirectML for the highest-performance GPU, so a laptop's
  discrete card is chosen over its integrated one. DirectML refuses software
  adapters (a machine with no GPU, or a virtual machine without one): there,
  `"dml"` runs on the CPU.
- A model with a fixed input size overrides `input_size`, with a warning.
- The constructor throws `std::runtime_error` when the model cannot be loaded or
  is not a supported YOLO model, and `std::invalid_argument` for bad arguments.
  `infer()` logs ONNX Runtime and OpenCV errors and returns an empty vector. It
  throws `std::invalid_argument` for thresholds outside [0, 1] or a filter that
  names a class the model does not have.
- Class filtering happens before NMS, inside the best-class pick: an anchor
  whose best class is filtered out still yields a detection if an allowed
  class scores above the threshold. Filtering `infer()`'s output instead would
  lose those.
- `class_names()` holds one name per class id; `class_name_source()` says where
  they came from (given, metadata, generated, or partial when the given or
  metadata names covered only some classes).
- NMS is per class, as in Ultralytics: boxes of different classes do not
  suppress each other.
- Timings cover preprocessing, inference and postprocessing. The constructor
  runs one warm-up inference, which is not counted.
- An `OnnxDetector` is not thread-safe: use one per thread.

## Models and presets

A model registry and a list of presets, read with `cv::FileStorage`
(`load_models`, `load_presets` in `model_registry.hpp`). Each file is a JSON
object holding one list:

```json
{ "models": [
  { "id": "game_a", "name": "Game A", "path": "models/game_a.onnx", "input_size": 640,
    "class_names_source": "metadata", "device": "cuda" }
] }
```

```json
{ "presets": [
  { "name": "a-default", "model_id": "game_a", "target_classes": ["enemy", 3],
    "conf": 0.4, "iou": 0.45, "max_distance": 200,
    "region": { "top": 0, "left": 0, "width": 640, "height": 640 } }
] }
```

- Models: `id` and `path` are required. Relative paths are resolved against
  the folder holding `models.json`. `class_names_source` is `metadata` (names
  from the model) or the path of a names file. `device` is `cuda` (the
  default), `dml` or `cpu`.
- Presets: `name` and `model_id` are required; every other field is optional.
  `target_classes` mixes class names and ids; absent, every class is reported.
  Names and ids are checked against the model's classes when the preset is
  applied, since only the loaded model knows them.
- Errors (a parse error, a missing or mistyped field, an out-of-range value, a
  duplicate id or name, a `model_id` with no model) throw `std::runtime_error`
  naming the file, entry and field. Unknown keys are logged as warnings, so a
  misspelled key does not pass silently.
- Write non-ASCII text as raw UTF-8: some OpenCV versions reject `\uXXXX`
  escapes and `null`.

## Switching models

`ModelSwitcher` builds a model on a worker thread while the current one keeps
running, and the thread that runs inference swaps it in between frames:

```cpp
ModelSwitcher switcher;
switcher.request({entry, preset});  // any thread; preset optional

// inference thread, once per frame, before infer():
if (std::optional<SwitchResult> result = switcher.take_result()) {
    if (result->model) {
        switcher.retire(std::exchange(active, std::move(result->model)));
        // apply result->preset, and result->classes (its targets, resolved for the new model)
    } else {
        // log result->error; the current model keeps running
    }
}
```

- No `infer()` is ever in flight on a model being replaced, and the swap needs
  no lock around `infer()`.
- The current model stays loaded during a build, so a failed build leaves it
  running. Peak memory is two models.
- One build runs at a time and the latest request wins: an older request still
  queued or building is discarded. `cancel()` drops pending work without a new
  build, for a change that needs none (a preset for the model already running).
- Retired models are destroyed on the worker thread, keeping ONNX Runtime
  session teardown off the inference thread.

## Test harness

```
test_detector <model.onnx> <video> [options]
test_detector --models <models.json> --model <id> <video> [options]
test_detector --models <models.json> --presets <presets.json> --preset <name> <video> [options]
```

| Option | Default |
| --- | --- |
| `--conf <float>` | 0.25 |
| `--iou <float>` | 0.45 |
| `--size <int>` | 640 (`<model.onnx>` only) |
| `--device <cuda\|dml\|cpu>` | cuda |
| `--names <file>` | names from the model (`<model.onnx>` only) |
| `--max-distance <px>` | half the shorter frame side |
| `--max-frames <n>` | the whole video |
| `--output <path>` | `reports/test_detector_output.mp4` |

| Option | Meaning |
| --- | --- |
| `--models <file>` | the model registry, `models.json` |
| `--presets <file>` | the presets, `presets.json`; needs `--models` |
| `--model <id>` | run a registry model |
| `--preset <name>` | run a preset: its model, targets, conf, iou and max-distance |
| `--switch-at <frame>:model=<id>` | switch to a model before `<frame>`; repeatable |
| `--switch-at <frame>:preset=<name>` | switch to a preset before `<frame>`; repeatable |

`--conf`, `--iou`, `--max-distance` and `--device`, when given, override the
presets and `models.json` for the whole run, switches included. For registry
models, set the input size and class names in `models.json`.

`--switch-at` exercises the switch an app makes when the game changes:

- `model=<id>` builds the model on `ModelSwitcher`'s worker thread while the
  current model keeps running, and swaps it in at the first frame after the
  build finishes. The new model runs without a preset: every class, and the
  flags' or default thresholds.
- `preset=<name>` for another model goes the same way. For the model already
  running, it applies at once, with no build, and cancels any build still
  pending.
- The latest switch wins. A failed build or an unknown target class is logged,
  and the run continues with the current model and preset.
- Ids and names are prefixed (`model=`, `preset=`) because a preset is often
  named after its model.

For each frame it prints the inference time, the detection count, the
selected target's center (the detection nearest the frame center, within the
max distance) and the model. At startup and at each switch it logs one line
with the model, provider, class count and names source, preset, targets,
thresholds and build time. When a model is swapped out it prints that model's
totals; at the end, the last model's totals and the run's. The output video
shows every detection in green, the target in red and the selection radius in
yellow.

The writer tries the `mp4v` codec, then H.264. If neither is available in your
OpenCV build, install OpenCV with FFmpeg (`"features": ["ffmpeg"]` on `opencv4`
in `vcpkg.json`).
