#include <onnxruntime/onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
struct Face {
    std::array<float, 15> v{};
};

struct Context {
    Ort::Env env;
    Ort::SessionOptions options;
    Ort::Session session;
    Ort::MemoryInfo memory;

    Context(const char* model, int threads)
        : env(ORT_LOGGING_LEVEL_WARNING, "pg3-yunet"),
          options(),
          session(nullptr),
          memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        options.SetIntraOpNumThreads(std::max(1, threads));
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, model, options);
    }
};

void set_error(char* err, size_t err_len, const std::string& msg) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s", msg.c_str());
}

float iou(const Face& a, const Face& b) {
    const float ax1 = a.v[0], ay1 = a.v[1], ax2 = ax1 + a.v[2], ay2 = ay1 + a.v[3];
    const float bx1 = b.v[0], by1 = b.v[1], bx2 = bx1 + b.v[2], by2 = by1 + b.v[3];
    const float ix1 = std::max(ax1, bx1), iy1 = std::max(ay1, by1);
    const float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
    const float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float uni = std::max(0.0f, a.v[2]) * std::max(0.0f, a.v[3]) +
                      std::max(0.0f, b.v[2]) * std::max(0.0f, b.v[3]) - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}
}  // namespace

extern "C" {

const char* yunet_version() {
    return OrtGetApiBase()->GetVersionString();
}

void* yunet_create(const char* model_path, int threads, char* err, size_t err_len) {
    try {
        if (!model_path || !*model_path) throw std::runtime_error("model path is empty");
        return new Context(model_path, threads);
    } catch (const std::exception& ex) {
        set_error(err, err_len, ex.what());
        return nullptr;
    }
}

void yunet_destroy(void* handle) {
    delete static_cast<Context*>(handle);
}

int yunet_detect(void* handle, const uint8_t* bgr, int width, int height,
                 float score_threshold, float nms_threshold, int top_k,
                 float* out_faces, int max_faces, char* err, size_t err_len) {
    try {
        if (!handle) throw std::runtime_error("YuNet context is null");
        if (!bgr) throw std::runtime_error("image pointer is null");
        if (width != 640 || height != 640) throw std::runtime_error("YuNet 2023mar bridge requires 640x640 input");
        if (!out_faces || max_faces < 1) throw std::runtime_error("output buffer is invalid");

        auto* ctx = static_cast<Context*>(handle);
        constexpr int W = 640, H = 640;
        std::vector<float> input(static_cast<size_t>(3) * H * W);
        const size_t plane = static_cast<size_t>(H) * W;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t src = (static_cast<size_t>(y) * W + x) * 3;
                const size_t dst = static_cast<size_t>(y) * W + x;
                input[dst] = static_cast<float>(bgr[src + 0]);
                input[plane + dst] = static_cast<float>(bgr[src + 1]);
                input[2 * plane + dst] = static_cast<float>(bgr[src + 2]);
            }
        }

        const std::array<int64_t, 4> shape{1, 3, H, W};
        auto tensor = Ort::Value::CreateTensor<float>(
            ctx->memory, input.data(), input.size(), shape.data(), shape.size());

        const char* input_names[] = {"input"};
        const char* output_names[] = {
            "cls_8", "cls_16", "cls_32",
            "obj_8", "obj_16", "obj_32",
            "bbox_8", "bbox_16", "bbox_32",
            "kps_8", "kps_16", "kps_32"
        };
        auto outputs = ctx->session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1,
                                        output_names, 12);
        if (outputs.size() != 12) throw std::runtime_error("YuNet returned unexpected output count");

        const int strides[3] = {8, 16, 32};
        std::vector<Face> candidates;
        candidates.reserve(8400);

        for (int si = 0; si < 3; ++si) {
            const int stride = strides[si];
            const int cols = W / stride;
            const int rows = H / stride;
            const size_t anchors = static_cast<size_t>(rows) * cols;

            const float* cls = outputs[si].GetTensorData<float>();
            const float* obj = outputs[si + 3].GetTensorData<float>();
            const float* bbox = outputs[si + 6].GetTensorData<float>();
            const float* kps = outputs[si + 9].GetTensorData<float>();

            const size_t cls_n = outputs[si].GetTensorTypeAndShapeInfo().GetElementCount();
            const size_t obj_n = outputs[si + 3].GetTensorTypeAndShapeInfo().GetElementCount();
            const size_t bbox_n = outputs[si + 6].GetTensorTypeAndShapeInfo().GetElementCount();
            const size_t kps_n = outputs[si + 9].GetTensorTypeAndShapeInfo().GetElementCount();
            if (cls_n < anchors || obj_n < anchors || bbox_n < anchors * 4 || kps_n < anchors * 10)
                throw std::runtime_error("YuNet output tensor shape mismatch");

            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const size_t idx = static_cast<size_t>(r) * cols + c;
                    const float cs = std::clamp(cls[idx], 0.0f, 1.0f);
                    const float os = std::clamp(obj[idx], 0.0f, 1.0f);
                    const float score = std::sqrt(cs * os);
                    if (score < score_threshold) continue;

                    Face face;
                    const float cx = (c + bbox[idx * 4 + 0]) * stride;
                    const float cy = (r + bbox[idx * 4 + 1]) * stride;
                    const float bw = std::exp(bbox[idx * 4 + 2]) * stride;
                    const float bh = std::exp(bbox[idx * 4 + 3]) * stride;
                    face.v[0] = cx - bw / 2.0f;
                    face.v[1] = cy - bh / 2.0f;
                    face.v[2] = bw;
                    face.v[3] = bh;
                    for (int n = 0; n < 5; ++n) {
                        face.v[4 + 2 * n] = (kps[idx * 10 + 2 * n] + c) * stride;
                        face.v[4 + 2 * n + 1] = (kps[idx * 10 + 2 * n + 1] + r) * stride;
                    }
                    face.v[14] = score;
                    candidates.push_back(face);
                }
            }
        }

        std::sort(candidates.begin(), candidates.end(), [](const Face& a, const Face& b) {
            return a.v[14] > b.v[14];
        });
        if (top_k > 0 && static_cast<int>(candidates.size()) > top_k)
            candidates.resize(static_cast<size_t>(top_k));

        std::vector<Face> kept;
        kept.reserve(std::min<size_t>(candidates.size(), static_cast<size_t>(max_faces)));
        for (const Face& face : candidates) {
            bool suppress = false;
            for (const Face& prev : kept) {
                if (iou(face, prev) >= nms_threshold) {
                    suppress = true;
                    break;
                }
            }
            if (!suppress) {
                kept.push_back(face);
                if (static_cast<int>(kept.size()) >= max_faces) break;
            }
        }

        for (size_t i = 0; i < kept.size(); ++i)
            std::memcpy(out_faces + i * 15, kept[i].v.data(), sizeof(float) * 15);
        return static_cast<int>(kept.size());
    } catch (const std::exception& ex) {
        set_error(err, err_len, ex.what());
        return -1;
    }
}

}  // extern "C"
