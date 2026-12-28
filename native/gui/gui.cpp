#include <net.h>
#include <gpu.h>
#include <layer.h>
#include <datareader.h>
#include <cstring>
#include <memory>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// Never let NCNN reference a buffer after the call, or read past the GGUF entry.
class Weights final : public ncnn::DataReader {
    const unsigned char* bytes;
    const size_t len;
public:
    mutable size_t pos = 0;
    Weights(const unsigned char* data, size_t size) : bytes(data), len(size) {}
    size_t read(void* dst, size_t size) const override {
        if (size > len - pos) return 0;
        std::memcpy(dst, bytes + pos, size);
        pos += size;
        return size;
    }
};

API int ai00_gui_open_v1(int device, const char* param, const unsigned char* data,
                         size_t size, ncnn::Net** output) noexcept try {
    if (device < 0 || device >= ncnn::get_gpu_count()) return 1;
    auto net = std::make_unique<ncnn::Net>();
    net->opt.use_vulkan_compute = true;
    net->set_vulkan_device(device);
    if (net->load_param_mem(param)) return 2;
    Weights weights(data, size);
    if (net->load_model(weights) || weights.pos != size) return 3;
    if (!net->opt.use_vulkan_compute || !net->vulkan_device()) return 4;
    for (const auto* layer : net->layers())
        if (!layer || !layer->support_vulkan) return 5;
    *output = net.release();
    return 0;
} catch (...) { return 6; }

API int ai00_gui_infer_v1(ncnn::Net* net, const float* input, int w, int h,
                          float* output, int cols, int rows) noexcept try {
    ncnn::Mat x(w, h, 3);
    if (x.empty()) return 1;
    for (int ch = 0; ch < 3; ch++)
        std::memcpy(x.channel(ch), input + ch*w*h, w*h*sizeof(float));
    auto ex = net->create_extractor();
    ncnn::Mat y;
    if (ex.input("in0", x) || ex.extract("out0", y)) return 2;
    if (y.empty() || y.elemsize != sizeof(float) || y.elempack != 1 ||
        y.w != cols || y.h != rows || y.c != 1 || y.d != 1) return 3;
    std::memcpy(output, y.data, cols*rows*sizeof(float));
    return 0;
} catch (...) { return 4; }

API void ai00_gui_free_v1(ncnn::Net* net) noexcept { delete net; }

API void ai00_gui_shutdown_v1() noexcept { ncnn::destroy_gpu_instance(); }
