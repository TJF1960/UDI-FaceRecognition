// Native ONNX Runtime bridge for the OpenCV Zoo SFace face-embedding model (face_recognition_sface_2021dec.onnx).
// Deliberately generic: input/output tensor names are read from the model itself. The caller supplies an already
// aligned 112x112 RGB face as a float32 NCHW tensor (values 0..255, no mean/scale -- exactly what OpenCV's
// FaceRecognizerSF feeds the network) and receives the raw embedding (128 floats for SFace).
#include <onnxruntime/onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
struct Context {
    Ort::Env env;
    Ort::SessionOptions options;
    Ort::Session session;
    Ort::MemoryInfo memory;
    std::string input_name;
    std::string output_name;

    Context(const char* model, int threads)
        : env(ORT_LOGGING_LEVEL_ERROR, "pg3-sface"),
          options(),
          session(nullptr),
          memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        options.SetIntraOpNumThreads(std::max(1, threads));
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, model, options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() < 1)
            throw std::runtime_error("unexpected model signature (expected 1 input, >=1 output)");
        Ort::AllocatorWithDefaultOptions alloc;
        input_name = session.GetInputNameAllocated(0, alloc).get();
        output_name = session.GetOutputNameAllocated(0, alloc).get();
    }
};

void set_error(char* err, size_t err_len, const std::string& msg) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s", msg.c_str());
}
}  // namespace

extern "C" {

const char* sface_version() {
    return OrtGetApiBase()->GetVersionString();
}

void* sface_create(const char* model_path, int threads, char* err, size_t err_len) {
    try {
        if (!model_path || !*model_path) throw std::runtime_error("model path is empty");
        return new Context(model_path, threads);
    } catch (const std::exception& ex) {
        set_error(err, err_len, ex.what());
        return nullptr;
    }
}

void sface_destroy(void* handle) {
    delete static_cast<Context*>(handle);
}

// Returns the number of floats the model produced (copied into `out` up to out_len), or -1 on error.
int sface_embed(void* handle, const float* nchw, int width, int height,
                float* out, int out_len, char* err, size_t err_len) {
    try {
        if (!handle) throw std::runtime_error("SFace context is null");
        if (!nchw) throw std::runtime_error("input pointer is null");
        if (width != 112 || height != 112) throw std::runtime_error("SFace requires a 112x112 aligned face");
        if (!out || out_len < 1) throw std::runtime_error("output buffer is invalid");

        auto* ctx = static_cast<Context*>(handle);
        const std::array<int64_t, 4> shape{1, 3, height, width};
        const size_t count = static_cast<size_t>(3) * height * width;
        auto tensor = Ort::Value::CreateTensor<float>(
            ctx->memory, const_cast<float*>(nchw), count, shape.data(), shape.size());

        const char* input_names[] = {ctx->input_name.c_str()};
        const char* output_names[] = {ctx->output_name.c_str()};
        auto outputs = ctx->session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
        if (outputs.size() != 1) throw std::runtime_error("SFace returned an unexpected output count");

        const size_t n = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        const float* data = outputs[0].GetTensorData<float>();
        std::memcpy(out, data, sizeof(float) * std::min<size_t>(n, static_cast<size_t>(out_len)));
        return static_cast<int>(n);
    } catch (const std::exception& ex) {
        set_error(err, err_len, ex.what());
        return -1;
    }
}

}  // extern "C"
