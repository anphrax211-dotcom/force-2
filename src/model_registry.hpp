#pragma once

#include "detection_params.hpp"

#include <optional>
#include <string>
#include <vector>

// Model registry (models.json) and presets (presets.json), read with
// cv::FileStorage. Both files are a JSON object holding one list:
//
//   models.json   {"models": [{"id": "game_a", "name": "Game A",
//                              "path": "models/game_a.onnx", "input_size": 640,
//                              "class_names_source": "metadata", "device": "cuda"}]}
//   presets.json  {"presets": [{"name": "a-default", "model_id": "game_a",
//                               "target_classes": ["name", 3], "conf": 0.4, "iou": 0.45,
//                               "max_distance": 200,
//                               "region": {"top": 0, "left": 0, "width": 640, "height": 640}}]}
//
// Write non-ASCII text as raw UTF-8: some OpenCV versions reject \uXXXX
// escapes and null. Unknown keys are logged as warnings, so a misspelled key
// does not pass silently.

struct ModelEntry {
    std::string id;    // required, unique
    std::string name;  // defaults to id
    // Required. Relative paths are resolved against the folder holding
    // models.json.
    std::string path;
    int input_size = 640;
    // "metadata" (names from the model, else class_<id>) or the path of a
    // names file, one name per line, resolved like `path`.
    std::string class_names_source = "metadata";
    std::string device = "cuda";  // "cuda", "dml" or "cpu"
};

// Capture region in screen pixels, as force's CaptureRegion.
struct PresetRegion {
    int top = 0;
    int left = 0;
    int width = 0;
    int height = 0;
};

// One entry of a preset's target_classes: a class name or a class id.
struct TargetClass {
    std::string name;  // empty when given as an id
    int id = -1;       // -1 when given as a name
};

// Every field but name and model_id is optional; an absent field leaves the
// current or default value in place.
struct Preset {
    std::string name;      // required, unique
    std::string model_id;  // required, must name an entry of models.json
    // Absent: every class. Present: a non-empty list.
    std::optional<std::vector<TargetClass>> target_classes;
    std::optional<float> conf;
    std::optional<float> iou;
    std::optional<int> max_distance;  // -1: the caller's default radius
    std::optional<PresetRegion> region;
};

// Throw std::runtime_error naming the file, entry and field on anything
// malformed: a parse error, a missing required field, a wrong type, an out of
// range value or a duplicate id/name.
std::vector<ModelEntry> load_models(const std::string& path);
// Also checks that every model_id names one of `models`.
std::vector<Preset> load_presets(const std::string& path, const std::vector<ModelEntry>& models);

// nullptr if there is no such entry.
const ModelEntry* find_model(const std::vector<ModelEntry>& models, const std::string& id);
const Preset* find_preset(const std::vector<Preset>& presets, const std::string& name);

// Class names to pass to the OnnxDetector constructor for `model`: empty for
// "metadata", else the names file. Throws std::runtime_error if the file
// cannot be read.
std::vector<std::string> class_names_for(const ModelEntry& model);

// Resolves a preset's target_classes against a model's class names (one per
// id). Absent target_classes gives ClassFilter() (every class). Throws
// std::runtime_error for a name the model does not have or an id out of range.
ClassFilter resolve_target_classes(const Preset& preset,
                                   const std::vector<std::string>& class_names);

// "name1, name2 (id), ..." for logs; "all" for ClassFilter().
std::string describe(const ClassFilter& filter, const std::vector<std::string>& class_names);
