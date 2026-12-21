#include "model_registry.hpp"

#include "detector.hpp"

#include <opencv2/core.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace {

// Where in which file a value sits, for error messages: "models.json: models[1] (id 'b')".
class Context {
public:
    Context(std::string file, std::string where) : file_(std::move(file)), where_(std::move(where)) {}
    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(file_ + ": " + where_ + ": " + message);
    }
    void name(const std::string& label) { where_ += " (" + label + ")"; }
    const std::string& file() const { return file_; }

private:
    std::string file_;
    std::string where_;
};

cv::FileStorage open_json(const std::string& path) {
    cv::FileStorage storage;
    try {
        storage.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    } catch (const cv::Exception& e) {
        throw std::runtime_error(path + ": cannot parse: " + e.what());
    }
    if (!storage.isOpened()) {
        throw std::runtime_error(path + ": cannot open");
    }
    return storage;
}

// The list stored under `key` in the top-level object.
cv::FileNode top_level_list(const cv::FileStorage& storage, const std::string& path,
                            const char* key) {
    const cv::FileNode root = storage.root();
    if (!root.isMap()) {
        throw std::runtime_error(path + ": the top level must be an object, {\"" +
                                 std::string(key) + "\": [...]}");
    }
    const cv::FileNode list = root[key];
    if (!list.isSeq()) {
        throw std::runtime_error(path + ": \"" + key + "\" must be a list");
    }
    return list;
}

void warn_unknown_keys(const cv::FileNode& node, std::initializer_list<const char*> known,
                       const Context& context, const std::string& where) {
    for (const cv::FileNode& child : node) {
        const std::string key = child.name();
        if (std::none_of(known.begin(), known.end(), [&](const char* k) { return key == k; })) {
            spdlog::warn("{}: {}: unknown key \"{}\" ignored", context.file(), where, key);
        }
    }
}

std::optional<std::string> read_string(const cv::FileNode& node, const char* key,
                                       const Context& context) {
    const cv::FileNode value = node[key];
    if (value.isNone()) {
        return std::nullopt;
    }
    if (!value.isString()) {
        context.fail("\"" + std::string(key) + "\" must be a string");
    }
    const std::string text = static_cast<std::string>(value);
    if (text.empty()) {
        context.fail("\"" + std::string(key) + "\" must not be empty");
    }
    return text;
}

std::string require_string(const cv::FileNode& node, const char* key, const Context& context) {
    std::optional<std::string> text = read_string(node, key, context);
    if (!text) {
        context.fail("\"" + std::string(key) + "\" is required");
    }
    return *text;
}

std::optional<int> read_int(const cv::FileNode& node, const char* key, const Context& context) {
    const cv::FileNode value = node[key];
    if (value.isNone()) {
        return std::nullopt;
    }
    if (!value.isInt()) {
        context.fail("\"" + std::string(key) + "\" must be an integer");
    }
    return static_cast<int>(value);
}

// Accepts integers too: 1 is a valid confidence.
std::optional<float> read_unit_float(const cv::FileNode& node, const char* key,
                                     const Context& context) {
    const cv::FileNode value = node[key];
    if (value.isNone()) {
        return std::nullopt;
    }
    if (!value.isReal() && !value.isInt()) {
        context.fail("\"" + std::string(key) + "\" must be a number");
    }
    const double number = static_cast<double>(value);
    if (!(number >= 0.0 && number <= 1.0)) {
        context.fail("\"" + std::string(key) + "\" must be in [0, 1], got " +
                     std::to_string(number));
    }
    return static_cast<float>(number);
}

std::string resolve_path(const std::filesystem::path& base_dir, const std::string& value) {
    std::filesystem::path path = std::filesystem::u8path(value);
    if (path.is_relative()) {
        path = base_dir / path;
    }
    return path.lexically_normal().u8string();
}

ModelEntry read_model(const cv::FileNode& node, Context context,
                      const std::filesystem::path& base_dir) {
    if (!node.isMap()) {
        context.fail("each model must be an object");
    }
    ModelEntry model;
    model.id = require_string(node, "id", context);
    context.name("id '" + model.id + "'");
    warn_unknown_keys(node, {"id", "name", "path", "input_size", "class_names_source", "device"},
                      context, "model '" + model.id + "'");

    model.name = read_string(node, "name", context).value_or(model.id);
    model.path = resolve_path(base_dir, require_string(node, "path", context));
    if (const auto size = read_int(node, "input_size", context)) {
        if (*size <= 0) {
            context.fail("\"input_size\" must be positive, got " + std::to_string(*size));
        }
        model.input_size = *size;
    }
    if (const auto source = read_string(node, "class_names_source", context)) {
        model.class_names_source =
            *source == "metadata" ? *source : resolve_path(base_dir, *source);
    }
    if (const auto device = read_string(node, "device", context)) {
        if (*device != "cuda" && *device != "dml" && *device != "cpu") {
            context.fail("\"device\" must be \"cuda\", \"dml\" or \"cpu\", got \"" + *device +
                         "\"");
        }
        model.device = *device;
    }
    return model;
}

std::vector<TargetClass> read_target_classes(const cv::FileNode& list, const Context& context) {
    if (!list.isSeq()) {
        context.fail("\"target_classes\" must be a list of class names or ids");
    }
    if (list.size() == 0) {
        context.fail(
            "\"target_classes\" is empty; leave the key out to track every class");
    }
    std::vector<TargetClass> targets;
    for (const cv::FileNode& item : list) {
        TargetClass target;
        if (item.isString()) {
            target.name = static_cast<std::string>(item);
        } else if (item.isInt()) {
            target.id = static_cast<int>(item);
            if (target.id < 0) {
                context.fail("negative class id " + std::to_string(target.id) +
                             " in \"target_classes\"");
            }
        } else {
            context.fail("\"target_classes\" entries must be class names or ids");
        }
        targets.push_back(std::move(target));
    }
    return targets;
}

PresetRegion read_region(const cv::FileNode& node, const Context& context) {
    if (!node.isMap()) {
        context.fail("\"region\" must be an object with top, left, width and height");
    }
    warn_unknown_keys(node, {"top", "left", "width", "height"}, context, "region");
    const auto field = [&](const char* key) {
        const std::optional<int> value = read_int(node, key, context);
        if (!value) {
            context.fail("\"region\" needs \"" + std::string(key) + "\"");
        }
        return *value;
    };
    PresetRegion region{field("top"), field("left"), field("width"), field("height")};
    if (region.top < 0 || region.left < 0 || region.width <= 0 || region.height <= 0) {
        context.fail("\"region\" needs top, left >= 0 and width, height > 0");
    }
    return region;
}

Preset read_preset(const cv::FileNode& node, Context context,
                   const std::vector<ModelEntry>& models) {
    if (!node.isMap()) {
        context.fail("each preset must be an object");
    }
    Preset preset;
    preset.name = require_string(node, "name", context);
    context.name("name '" + preset.name + "'");
    warn_unknown_keys(node,
                      {"name", "model_id", "target_classes", "conf", "iou", "max_distance",
                       "region"},
                      context, "preset '" + preset.name + "'");

    preset.model_id = require_string(node, "model_id", context);
    if (find_model(models, preset.model_id) == nullptr) {
        context.fail("\"model_id\" '" + preset.model_id + "' is not in the model registry");
    }
    if (const cv::FileNode targets = node["target_classes"]; !targets.isNone()) {
        preset.target_classes = read_target_classes(targets, context);
    }
    preset.conf = read_unit_float(node, "conf", context);
    preset.iou = read_unit_float(node, "iou", context);
    preset.max_distance = read_int(node, "max_distance", context);
    if (preset.max_distance && *preset.max_distance < -1) {
        context.fail("\"max_distance\" must be -1 (default radius) or >= 0");
    }
    if (const cv::FileNode region = node["region"]; !region.isNone()) {
        preset.region = read_region(region, context);
    }
    return preset;
}

}  // namespace

std::vector<ModelEntry> load_models(const std::string& path) {
    const cv::FileStorage storage = open_json(path);
    const cv::FileNode list = top_level_list(storage, path, "models");
    const std::filesystem::path base_dir = std::filesystem::u8path(path).parent_path();

    std::vector<ModelEntry> models;
    for (std::size_t i = 0; i < list.size(); ++i) {
        Context context(path, "models[" + std::to_string(i) + "]");
        ModelEntry model = read_model(list[static_cast<int>(i)], context, base_dir);
        if (find_model(models, model.id) != nullptr) {
            context.fail("duplicate model id '" + model.id + "'");
        }
        models.push_back(std::move(model));
    }
    if (models.empty()) {
        throw std::runtime_error(path + ": \"models\" is empty");
    }
    return models;
}

std::vector<Preset> load_presets(const std::string& path, const std::vector<ModelEntry>& models) {
    const cv::FileStorage storage = open_json(path);
    const cv::FileNode list = top_level_list(storage, path, "presets");

    std::vector<Preset> presets;
    for (std::size_t i = 0; i < list.size(); ++i) {
        Context context(path, "presets[" + std::to_string(i) + "]");
        Preset preset = read_preset(list[static_cast<int>(i)], context, models);
        if (find_preset(presets, preset.name) != nullptr) {
            context.fail("duplicate preset name '" + preset.name + "'");
        }
        presets.push_back(std::move(preset));
    }
    return presets;
}

const ModelEntry* find_model(const std::vector<ModelEntry>& models, const std::string& id) {
    const auto it = std::find_if(models.begin(), models.end(),
                                 [&](const ModelEntry& model) { return model.id == id; });
    return it == models.end() ? nullptr : &*it;
}

const Preset* find_preset(const std::vector<Preset>& presets, const std::string& name) {
    const auto it = std::find_if(presets.begin(), presets.end(),
                                 [&](const Preset& preset) { return preset.name == name; });
    return it == presets.end() ? nullptr : &*it;
}

std::vector<std::string> class_names_for(const ModelEntry& model) {
    if (model.class_names_source == "metadata") {
        return {};
    }
    return OnnxDetector::load_class_names(model.class_names_source);
}

ClassFilter resolve_target_classes(const Preset& preset,
                                   const std::vector<std::string>& class_names) {
    if (!preset.target_classes) {
        return ClassFilter();
    }
    std::vector<int> ids;
    for (const TargetClass& target : *preset.target_classes) {
        if (target.name.empty()) {
            if (target.id >= static_cast<int>(class_names.size())) {
                throw std::runtime_error("preset '" + preset.name + "': class id " +
                                         std::to_string(target.id) + " is outside the model's " +
                                         std::to_string(class_names.size()) + " classes");
            }
            ids.push_back(target.id);
        } else {
            const auto it = std::find(class_names.begin(), class_names.end(), target.name);
            if (it == class_names.end()) {
                throw std::runtime_error("preset '" + preset.name + "': the model has no class '" +
                                         target.name + "'");
            }
            ids.push_back(static_cast<int>(it - class_names.begin()));
        }
    }
    return ClassFilter(std::move(ids));
}

std::string describe(const ClassFilter& filter, const std::vector<std::string>& class_names) {
    if (filter.all()) {
        return "all";
    }
    std::string out;
    for (const int id : filter.ids()) {
        if (!out.empty()) {
            out += ", ";
        }
        const bool named = id >= 0 && static_cast<std::size_t>(id) < class_names.size();
        out += (named ? class_names[static_cast<std::size_t>(id)] : "?") + " (" +
               std::to_string(id) + ")";
    }
    return out;
}
