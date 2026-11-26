// CUDA NVRTC letterbox preprocessor and device mask decoder.

#include "gpu_prep_ops.hpp"

#if defined(HAS_CUDA_PREPROCESS)

#include "cpu_prep_ops.hpp"
#include "cuda_kernels_src.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace astro
{

    namespace
    {
        constexpr int kResizeCoefScale = 2048; // OpenCV INTER_RESIZE_COEF_SCALE

        template <typename T>
        cudaError_t devAlloc(T **ptr, size_t bytes) { return cudaMalloc(reinterpret_cast<void **>(ptr), bytes); }

        short saturateShort(float v)
        {
            long r = std::lrint(v); // cvRound: round half to even
            return static_cast<short>(std::min<long>(32767, std::max<long>(-32768, r)));
        }

        // Replicates cv::resize's INTER_LINEAR fixed-point tables: per destination index the two
        // source indices and their weights (scaled by 2048).
        void resizeTable(int src_len, int dst_len, bool clamp_weights, std::vector<int> &ofs, std::vector<short> &w)
        {
            ofs.resize(2 * dst_len);
            w.resize(2 * dst_len);
            double inv_scale = static_cast<double>(dst_len) / src_len;
            double scale = 1.0 / inv_scale;
            for (int d = 0; d < dst_len; ++d)
            {
                float f = static_cast<float>((d + 0.5) * scale - 0.5);
                int s = static_cast<int>(std::floor(f));
                f -= s;
                if (clamp_weights) // horizontal pass clamps the coordinate itself
                {
                    if (s < 0)
                        f = 0.f, s = 0;
                    if (s >= src_len - 1)
                        f = 0.f, s = src_len - 1;
                }
                ofs[2 * d] = std::min(std::max(s, 0), src_len - 1); // vertical pass clamps the rows
                ofs[2 * d + 1] = std::min(std::max(s + 1, 0), src_len - 1);
                w[2 * d] = saturateShort((1.f - f) * kResizeCoefScale);
                w[2 * d + 1] = saturateShort(f * kResizeCoefScale);
            }
        }
    } // namespace

    struct GpuPreprocessor::Impl
    {
        int target_w, target_h;
        cudaStream_t stream{nullptr};
        std::string error;
        std::string report;
        int simd_rounding{1};

        CUmodule module{nullptr};
        CUfunction k_letterbox{nullptr}, k_decode_masks{nullptr};

        // Grow-on-demand scratch for GPU mask decode (persist across frames; freed in ~Impl)
        float *d_mcoeffs{nullptr}, *d_mbx{nullptr}, *d_mby{nullptr};
        int *d_mbw{nullptr}, *d_mbh{nullptr}, *d_moff{nullptr};
        unsigned char *d_mout{nullptr};
        size_t cap_det{0}, cap_out{0};
        std::vector<unsigned char> h_mout_buf;

        bool use_zero_copy{false};
        int fw{0}, fh{0};
        unsigned char *h_pinned{nullptr};
        unsigned char *d_src{nullptr};
        int *d_xofs{nullptr}, *d_yofs{nullptr};
        short *d_alpha{nullptr}, *d_beta{nullptr};
        LetterboxInfo geo;
        int unpad_w{0}, unpad_h{0}, left{0}, top{0};

        ~Impl()
        {
            releaseFrameBuffers();
            cudaFree(d_mcoeffs);
            cudaFree(d_mbx);
            cudaFree(d_mby);
            cudaFree(d_mbw);
            cudaFree(d_mbh);
            cudaFree(d_moff);
            cudaFree(d_mout);
            if (module)
                cuModuleUnload(module);
        }

        void releaseFrameBuffers()
        {
            if (h_pinned)
            {
                cudaFreeHost(h_pinned);
                h_pinned = nullptr;
            }
            if (!use_zero_copy && d_src)
            {
                cudaFree(d_src);
            }
            d_src = nullptr;
            cudaFree(d_xofs);
            cudaFree(d_yofs);
            cudaFree(d_alpha);
            cudaFree(d_beta);
            d_xofs = d_yofs = nullptr;
            d_alpha = d_beta = nullptr;
            fw = fh = 0;
        }

        bool fail(const std::string &msg)
        {
            error = msg;
            return false;
        }

        bool cudaOk(cudaError_t e, const char *what)
        {
            return e == cudaSuccess || fail(std::string(what) + ": " + cudaGetErrorString(e));
        }

        bool cuOk(CUresult r, const char *what)
        {
            if (r == CUDA_SUCCESS)
                return true;
            const char *s = nullptr;
            cuGetErrorString(r, &s);
            return fail(std::string(what) + ": " + (s ? s : "unknown CUDA driver error"));
        }

        bool compileKernels()
        {
            int dev = 0, major = 0, minor = 0;
            int is_integrated = 0, can_map = 0;
            if (!cudaOk(cudaFree(nullptr), "cudaFree(0) (CUDA runtime init)") ||
                !cudaOk(cudaGetDevice(&dev), "cudaGetDevice") ||
                !cudaOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "compute capability") ||
                !cudaOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "compute capability") ||
                !cuOk(cuInit(0), "cuInit"))
                return false;
            cudaDeviceGetAttribute(&is_integrated, cudaDevAttrIntegrated, dev);
            cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
            use_zero_copy = (is_integrated == 1 && can_map == 1);
            const int device_arch = major * 10 + minor;

            // Newest architecture this NVRTC can target that does not exceed the device: native cubin
            // when equal, otherwise PTX that the driver JIT-compiles forward.
            int target_arch = device_arch;
            int n_archs = 0;
            if (nvrtcGetNumSupportedArchs(&n_archs) == NVRTC_SUCCESS && n_archs > 0)
            {
                std::vector<int> archs(n_archs);
                nvrtcGetSupportedArchs(archs.data());
                int best = 0;
                for (int a : archs)
                    if (a <= device_arch)
                        best = std::max(best, a);
                if (best == 0)
                    return fail("NVRTC supports no architecture <= sm_" + std::to_string(device_arch));
                target_arch = best;
            }
            const bool native = (target_arch == device_arch);
            std::string arch_opt = std::string("--gpu-architecture=") + (native ? "sm_" : "compute_") + std::to_string(target_arch);
            const char *opts[] = {arch_opt.c_str(), "--fmad=false", "--std=c++14"};

            nvrtcProgram prog;
            if (nvrtcCreateProgram(&prog, kCudaKernelSrc, "cuda_kernels.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
                return fail("nvrtcCreateProgram failed");
            nvrtcResult res = nvrtcCompileProgram(prog, 3, opts);
            if (res != NVRTC_SUCCESS)
            {
                size_t log_size = 0;
                nvrtcGetProgramLogSize(prog, &log_size);
                std::string log(log_size, '\0');
                nvrtcGetProgramLog(prog, &log[0]);
                nvrtcDestroyProgram(&prog);
                return fail(std::string("NVRTC compile failed (") + nvrtcGetErrorString(res) + "):\n" + log);
            }
            size_t size = 0;
            std::vector<char> image;
            if (native)
            {
                nvrtcGetCUBINSize(prog, &size);
                image.resize(size);
                nvrtcGetCUBIN(prog, image.data());
            }
            else
            {
                nvrtcGetPTXSize(prog, &size);
                image.resize(size);
                nvrtcGetPTX(prog, image.data());
            }
            nvrtcDestroyProgram(&prog);

            if (!cuOk(cuModuleLoadData(&module, image.data()), "cuModuleLoadData") ||
                !cuOk(cuModuleGetFunction(&k_letterbox, module, "letterbox_normalize"), "kernel letterbox_normalize") ||
                !cuOk(cuModuleGetFunction(&k_decode_masks, module, "decode_masks"), "kernel decode_masks"))
                return false;

            std::ostringstream ss;
            ss << "kernels compiled with NVRTC for sm_" << device_arch
               << (native ? "" : " (PTX " + std::to_string(target_arch) + ", driver JIT)");
            report = ss.str();
            return true;
        }

        bool ensureFrameSize(int w, int h)
        {
            if (w == fw && h == fh)
                return true;
            releaseFrameBuffers();
            const size_t bytes = size_t(w) * h * 3;

            // Letterbox geometry: identical arithmetic to ImagePreprocessor::letterbox
            float scale = std::min(static_cast<float>(target_w) / static_cast<float>(w),
                                   static_cast<float>(target_h) / static_cast<float>(h));
            unpad_w = static_cast<int>(std::round(w * scale));
            unpad_h = static_cast<int>(std::round(h * scale));
            float dw = static_cast<float>(target_w - unpad_w) / 2.0f;
            float dh = static_cast<float>(target_h - unpad_h) / 2.0f;
            left = static_cast<int>(std::round(dw - 0.1f));
            top = static_cast<int>(std::round(dh - 0.1f));
            geo.original_width = w;
            geo.original_height = h;
            geo.target_width = target_w;
            geo.target_height = target_h;
            geo.scale = scale;
            geo.pad_w = static_cast<float>(left); // padding actually applied (see ImagePreprocessor::letterbox)
            geo.pad_h = static_cast<float>(top);

            std::vector<int> xofs, yofs;
            std::vector<short> alpha, beta;
            resizeTable(w, unpad_w, true, xofs, alpha);
            resizeTable(h, unpad_h, false, yofs, beta);

            bool ok = false;
            if (use_zero_copy)
            {
                ok = cudaOk(cudaHostAlloc(reinterpret_cast<void **>(&h_pinned), bytes,
                                         cudaHostAllocMapped | cudaHostAllocWriteCombined),
                            "cudaHostAlloc(frame, mapped)") &&
                     cudaOk(cudaHostGetDevicePointer(reinterpret_cast<void **>(&d_src), h_pinned, 0),
                            "cudaHostGetDevicePointer(frame)");
            }
            else
            {
                ok = cudaOk(cudaHostAlloc(reinterpret_cast<void **>(&h_pinned), bytes, cudaHostAllocDefault),
                            "cudaHostAlloc(frame)") &&
                     cudaOk(devAlloc(&d_src, bytes), "cudaMalloc(frame)");
            }

            ok = ok &&
                 cudaOk(devAlloc(&d_xofs, xofs.size() * sizeof(int)), "cudaMalloc(xofs)") &&
                 cudaOk(devAlloc(&d_yofs, yofs.size() * sizeof(int)), "cudaMalloc(yofs)") &&
                 cudaOk(devAlloc(&d_alpha, alpha.size() * sizeof(short)), "cudaMalloc(alpha)") &&
                 cudaOk(devAlloc(&d_beta, beta.size() * sizeof(short)), "cudaMalloc(beta)") &&
                 cudaOk(cudaMemcpy(d_xofs, xofs.data(), xofs.size() * sizeof(int), cudaMemcpyHostToDevice), "upload xofs") &&
                 cudaOk(cudaMemcpy(d_yofs, yofs.data(), yofs.size() * sizeof(int), cudaMemcpyHostToDevice), "upload yofs") &&
                 cudaOk(cudaMemcpy(d_alpha, alpha.data(), alpha.size() * sizeof(short), cudaMemcpyHostToDevice), "upload alpha") &&
                 cudaOk(cudaMemcpy(d_beta, beta.data(), beta.size() * sizeof(short), cudaMemcpyHostToDevice), "upload beta");
            if (!ok)
            {
                releaseFrameBuffers();
                return false;
            }
            fw = w;
            fh = h;
            return true;
        }

        bool launch(CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, void **args, const char *name)
        {
            return cuOk(cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, reinterpret_cast<CUstream>(stream), args, nullptr), name);
        }

        bool run(const cv::Mat &bgr_in, float *d_out, LetterboxInfo &info, bool sync = true)
        {
            cv::Mat bgr = bgr_in;
            if (bgr.type() == CV_8UC1)
                cv::cvtColor(bgr_in, bgr, cv::COLOR_GRAY2BGR);
            else if (bgr.type() == CV_8UC4)
                cv::cvtColor(bgr_in, bgr, cv::COLOR_BGRA2BGR);
            if (bgr.type() != CV_8UC3)
                return fail("unsupported frame type (expected 8-bit BGR)");
            if (!bgr.isContinuous())
                bgr = bgr.clone();

            int w = bgr.cols, h = bgr.rows;
            if (!ensureFrameSize(w, h))
                return false;
            const size_t bytes = size_t(w) * h * 3;

            // Zero-copy writes directly to unified memory on Jetson; pinned DMA upload on discrete GPUs.
            std::memcpy(h_pinned, bgr.data, bytes);
            if (!use_zero_copy)
            {
                if (!cudaOk(cudaMemcpyAsync(d_src, h_pinned, bytes, cudaMemcpyHostToDevice, stream), "frame upload"))
                    return false;
            }

            void *a4[] = {&d_src, &d_out, &w, &target_w, &target_h, &unpad_w, &unpad_h, &left, &top,
                          &d_xofs, &d_alpha, &d_yofs, &d_beta, &simd_rounding};
            if (!launch(k_letterbox, (target_w + 31) / 32, (target_h + 7) / 8, 32, 8, a4, "letterbox_normalize") ||
                (sync && !cudaOk(cudaStreamSynchronize(stream), "preprocess sync")))
                return false;
            info = geo;
            return true;
        }

        bool ensureMaskBuffers(size_t n_det, size_t out_px)
        {
            if (n_det > cap_det)
            {
                size_t cap = n_det + 64; // headroom to avoid reallocating every frame
                cudaFree(d_mcoeffs);
                cudaFree(d_mbx);
                cudaFree(d_mby);
                cudaFree(d_mbw);
                cudaFree(d_mbh);
                cudaFree(d_moff);
                if (!cudaOk(devAlloc(&d_mcoeffs, cap * 32 * sizeof(float)), "cudaMalloc(mask coeffs)") ||
                    !cudaOk(devAlloc(&d_mbx, cap * sizeof(float)), "cudaMalloc(mask box_x)") ||
                    !cudaOk(devAlloc(&d_mby, cap * sizeof(float)), "cudaMalloc(mask box_y)") ||
                    !cudaOk(devAlloc(&d_mbw, cap * sizeof(int)), "cudaMalloc(mask bw)") ||
                    !cudaOk(devAlloc(&d_mbh, cap * sizeof(int)), "cudaMalloc(mask bh)") ||
                    !cudaOk(devAlloc(&d_moff, (cap + 1) * sizeof(int)), "cudaMalloc(mask offset)"))
                    return false;
                cap_det = cap;
            }
            if (out_px > cap_out)
            {
                size_t cap = out_px + out_px / 4 + 1; // 25% headroom
                cudaFree(d_mout);
                if (!cudaOk(devAlloc(&d_mout, cap), "cudaMalloc(mask out)"))
                    return false;
                cap_out = cap;
            }
            return true;
        }

        // GPU instance-mask decode from the engine's device proto (output1), filling each det.mask.
        bool decodeMasks(const float *d_proto, int ph, int pw, const LetterboxInfo &info, std::vector<Detection> &dets)
        {
            const int N = static_cast<int>(dets.size());
            if (N == 0)
                return true;

            std::vector<float> hc;
            hc.reserve(static_cast<size_t>(N) * 32);
            std::vector<float> hbx(N), hby(N);
            std::vector<int> hbw(N), hbh(N), hoff(N + 1);
            long total = 0;
            for (int i = 0; i < N; ++i)
            {
                const cv::Rect2f &b = dets[i].box;
                int x = std::min(std::max(static_cast<int>(std::floor(b.x)), 0), info.original_width - 1);
                int y = std::min(std::max(static_cast<int>(std::floor(b.y)), 0), info.original_height - 1);
                int w = std::min(std::max(static_cast<int>(std::round(b.width)), 1), info.original_width - x);
                int h = std::min(std::max(static_cast<int>(std::round(b.height)), 1), info.original_height - y);
                hbx[i] = static_cast<float>(x);
                hby[i] = static_cast<float>(y);
                hbw[i] = w;
                hbh[i] = h;
                hoff[i] = static_cast<int>(total);
                total += static_cast<long>(w) * h;
                const std::vector<float> &mc = dets[i].mask_coeffs;
                for (int k = 0; k < 32; ++k)
                    hc.push_back(k < static_cast<int>(mc.size()) ? mc[k] : 0.0f);
            }
            hoff[N] = static_cast<int>(total);
            if (total <= 0)
                return true;
            if (total > (1L << 28)) // > 256M mask pixels: pathological, leave masks to the CPU path
                return fail("GPU mask decode skipped: " + std::to_string(total) + " pixels exceeds cap");
            if (!ensureMaskBuffers(static_cast<size_t>(N), static_cast<size_t>(total)))
                return false;

            if (!cudaOk(cudaMemcpyAsync(d_mcoeffs, hc.data(), hc.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "upload mask coeffs") ||
                !cudaOk(cudaMemcpyAsync(d_mbx, hbx.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream), "upload mask box_x") ||
                !cudaOk(cudaMemcpyAsync(d_mby, hby.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream), "upload mask box_y") ||
                !cudaOk(cudaMemcpyAsync(d_mbw, hbw.data(), N * sizeof(int), cudaMemcpyHostToDevice, stream), "upload mask bw") ||
                !cudaOk(cudaMemcpyAsync(d_mbh, hbh.data(), N * sizeof(int), cudaMemcpyHostToDevice, stream), "upload mask bh") ||
                !cudaOk(cudaMemcpyAsync(d_moff, hoff.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload mask offset"))
                return false;

            const float *proto = d_proto;
            float scale = info.scale, pad_w = info.pad_w, pad_h = info.pad_h, inv_stride = 1.0f / 4.0f;
            int n = N, pph = ph, ppw = pw;
            void *args[] = {&proto, &d_mcoeffs, &d_mbx, &d_mby, &d_mbw, &d_mbh, &d_moff, &d_mout,
                            &n, &pph, &ppw, &scale, &pad_w, &pad_h, &inv_stride};
            unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            if (!launch(k_decode_masks, blocks, 1, 256, 1, args, "decode_masks"))
                return false;

            if (h_mout_buf.size() < static_cast<size_t>(total))
                h_mout_buf.resize(static_cast<size_t>(total));
            if (!cudaOk(cudaMemcpyAsync(h_mout_buf.data(), d_mout, total, cudaMemcpyDeviceToHost, stream), "download masks") ||
                !cudaOk(cudaStreamSynchronize(stream), "mask decode sync"))
                return false;

            for (int i = 0; i < N; ++i)
            {
                cv::Mat m(hbh[i], hbw[i], CV_8U);
                std::memcpy(m.data, h_mout_buf.data() + hoff[i], static_cast<size_t>(hbw[i]) * hbh[i]);
                dets[i].mask = m;
            }
            return true;
        }

        // Verifies GPU vs OpenCV CPU preprocessing on a synthetic frame. Returns mismatching values.
        bool verifyAgainstCpu(const cv::Mat &frame, float *d_tmp, size_t &mismatches, float &max_diff)
        {
            ImagePreprocessor cpu(target_w, target_h);
            std::vector<float> ref;
            LetterboxInfo info;
            cpu.process(frame, ref, info);
            std::vector<float> got(ref.size());
            if (!run(frame, d_tmp, info) ||
                !cudaOk(cudaMemcpy(got.data(), d_tmp, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "self-test download"))
                return false;
            mismatches = 0;
            max_diff = 0.f;
            for (size_t i = 0; i < ref.size(); ++i)
            {
                float d = std::fabs(ref[i] - got[i]);
                if (d > 0.f)
                {
                    ++mismatches;
                    max_diff = std::max(max_diff, d);
                }
            }
            return true;
        }

        bool selfTest()
        {
            float *d_tmp = nullptr;
            if (!cudaOk(devAlloc(&d_tmp, size_t(3) * target_w * target_h * sizeof(float)), "cudaMalloc(self-test)"))
                return false;

            // Smooth random "field-like" frames: 1920x1080 (non-integer resize ratio, picks the rounding
            // variant) and 1366x768 (a second resize ratio).
            auto synth = [](int w, int h, int seed)
            {
                cv::Mat m(h, w, CV_8UC3);
                cv::RNG rng(seed);
                rng.fill(m, cv::RNG::UNIFORM, 0, 256);
                cv::GaussianBlur(m, m, cv::Size(0, 0), 3.0);
                cv::Mat ramp(h, w, CV_8UC3);
                for (int y = 0; y < h; ++y)
                    ramp.row(y).setTo(cv::Scalar(y * 200 / h, 80, 255 - y * 200 / h));
                cv::addWeighted(m, 0.6, ramp, 0.4, 0, m);
                return m;
            };
            cv::Mat f1 = synth(1920, 1080, 7), f2 = synth(1366, 768, 11);

            size_t mis[2] = {0, 0};
            float mx[2] = {0.f, 0.f};
            bool ok = true;
            for (int variant = 0; variant < 2 && ok; ++variant)
            {
                simd_rounding = variant;
                ok = verifyAgainstCpu(f1, d_tmp, mis[variant], mx[variant]);
            }
            size_t mis2 = 0;
            float mx2 = 0.f;
            if (ok)
            {
                simd_rounding = (mis[1] <= mis[0]) ? 1 : 0;
                ok = verifyAgainstCpu(f2, d_tmp, mis2, mx2);
            }
            cudaFree(d_tmp);
            releaseFrameBuffers();
            if (!ok)
                return false;

            const size_t total = size_t(3) * target_w * target_h;
            size_t mis1 = mis[simd_rounding];
            float mx1 = mx[simd_rounding];
            std::ostringstream ss;
            ss << report << "; self-test vs OpenCV CPU: ";
            if (mis1 == 0 && mis2 == 0)
                ss << "bit-exact";
            else
                ss << (mis1 + mis2) << " of " << 2 * total << " input values differ (max " << std::max(mx1, mx2) * 255.f << "/255)";
            ss << " [resize rounding "
               << (simd_rounding ? "SIMD" : "scalar") << ", "
               << (use_zero_copy ? "Jetson Unified Zero-Copy" : "PCIe DMA Pinned") << "]";
            report = ss.str();
            return true;
        }
    };

    GpuPreprocessor::GpuPreprocessor(int target_width, int target_height)
        : impl_(std::make_unique<Impl>())
    {
        impl_->target_w = target_width;
        impl_->target_h = target_height;
    }

    GpuPreprocessor::~GpuPreprocessor() = default;

    bool GpuPreprocessor::init(void *cuda_stream)
    {
        impl_->stream = static_cast<cudaStream_t>(cuda_stream);
        if (!impl_->compileKernels())
            return false;
        return impl_->selfTest();
    }

    bool GpuPreprocessor::process(const cv::Mat &bgr, void *d_input, LetterboxInfo &info, bool sync)
    {
        return impl_->run(bgr, static_cast<float *>(d_input), info, sync);
    }

    bool GpuPreprocessor::decodeMasks(const void *d_proto, int proto_h, int proto_w,
                                      const LetterboxInfo &info, std::vector<Detection> &dets)
    {
        return impl_->decodeMasks(static_cast<const float *>(d_proto), proto_h, proto_w, info, dets);
    }

    const std::string &GpuPreprocessor::lastError() const { return impl_->error; }
    const std::string &GpuPreprocessor::selfTestReport() const { return impl_->report; }

} // namespace astro

#else // !HAS_CUDA_PREPROCESS: built without TensorRT/NVRTC -> report unavailable, the app uses the CPU path

namespace astro
{
    struct GpuPreprocessor::Impl
    {
        std::string error{"this binary was built without NVRTC / CUDA driver support (see CMake warnings)"};
        std::string report;
    };
    GpuPreprocessor::GpuPreprocessor(int, int) : impl_(std::make_unique<Impl>()) {}
    GpuPreprocessor::~GpuPreprocessor() = default;
    bool GpuPreprocessor::init(void *) { return false; }
    bool GpuPreprocessor::process(const cv::Mat &, void *, LetterboxInfo &, bool) { return false; }
    bool GpuPreprocessor::decodeMasks(const void *, int, int, const LetterboxInfo &, std::vector<Detection> &) { return false; }
    const std::string &GpuPreprocessor::lastError() const { return impl_->error; }
    const std::string &GpuPreprocessor::selfTestReport() const { return impl_->report; }
} // namespace astro

#endif
