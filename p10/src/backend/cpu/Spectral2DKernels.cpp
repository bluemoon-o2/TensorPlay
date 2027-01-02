#include "Spectral2DKernels.h"

#include "Dispatcher.h"
#include "Exception.h"
#include "Complex.h"
#include "Parallel.h"
#include "pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#if defined(USE_MKL)
#include <mkl_dfti.h>
#include <atomic>
#include <climits>
#include <memory>
#include <mutex>
#endif

namespace tensorplay {
namespace cpu {

#if defined(USE_MKL)
Tensor _fft_c2c_cpu(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool forward);
Tensor _fft_r2c_cpu(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool onesided);
Tensor _fft_c2r_cpu(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, int64_t last_dim_size);
#endif

namespace {

template <typename T>
const std::complex<T>* pocketfft_complex_input(const void* data) {
    return reinterpret_cast<const std::complex<T>*>(data);
}

template <typename T>
std::complex<T>* pocketfft_complex_output(void* data) {
    return reinterpret_cast<std::complex<T>*>(data);
}

struct FFT2Args {
    int64_t first_dim;
    int64_t last_dim;
    int64_t first_size;
    int64_t last_size;
};

enum class FFTNorm { none, by_root_n, by_n };

int64_t wrap_fft_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    TP_CHECK(dim >= 0 && dim < ndim, "FFT dimension is out of range");
    return dim;
}

FFT2Args canonicalize_fft2(const Tensor& self,
                           const std::optional<std::vector<int64_t>>& s,
                           const std::vector<int64_t>& dim,
                           bool inverse_real) {
    TP_CHECK(self.dim() >= 2, "FFT2 expects an input with at least two dimensions");
    TP_CHECK(dim.size() == 2, "FFT2 expects exactly two transform dimensions");
    const int64_t first_dim = wrap_fft_dim(dim[0], self.dim());
    const int64_t last_dim = wrap_fft_dim(dim[1], self.dim());
    TP_CHECK(first_dim != last_dim, "FFT transform dimensions must be unique");
    if (s.has_value()) {
        TP_CHECK(s->size() == 2,
                 "FFT2 shape and dimension arguments must have the same length");
    }

    auto resolve_size = [&](size_t index, int64_t source_dim) {
        int64_t size = s.has_value() ? (*s)[index] : -1;
        if (size == -1) {
            size = inverse_real && index == 1
                ? 2 * (self.size(source_dim) - 1)
                : self.size(source_dim);
        }
        TP_CHECK(size > 0, "FFT size must be positive");
        return size;
    };

    return {first_dim, last_dim,
            resolve_size(0, first_dim), resolve_size(1, last_dim)};
}

FFTNorm norm_from_string(const std::string& norm, bool forward) {
    if (norm == "backward") return forward ? FFTNorm::none : FFTNorm::by_n;
    if (norm == "forward") return forward ? FFTNorm::by_n : FFTNorm::none;
    if (norm == "ortho") return FFTNorm::by_root_n;
    TP_THROW(RuntimeError, "Invalid normalization mode: \"", norm, "\"");
    return FFTNorm::none;
}

template <typename T>
T norm_factor(FFTNorm mode, int64_t n) {
    switch (mode) {
        case FFTNorm::none: return T(1);
        case FFTNorm::by_root_n: return T(1) / std::sqrt(T(n));
        case FFTNorm::by_n: return T(1) / T(n);
    }
    return T(1);
}

bool is_complex(DType dtype) {
    return dtype == DType::ComplexFloat || dtype == DType::ComplexDouble;
}

DType complex_dtype(DType dtype) {
    TP_CHECK(dtype == DType::Float32 || dtype == DType::Float64,
             "Unsupported real dtype for FFT");
    return dtype == DType::Float64 ? DType::ComplexDouble : DType::ComplexFloat;
}

DType real_dtype(DType dtype) {
    TP_CHECK(dtype == DType::ComplexFloat || dtype == DType::ComplexDouble,
             "Unsupported complex dtype for FFT");
    return dtype == DType::ComplexDouble ? DType::Float64 : DType::Float32;
}

std::vector<int64_t> sizes_of(const Tensor& tensor) {
    return static_cast<std::vector<int64_t>>(tensor.shape());
}

std::vector<std::ptrdiff_t> byte_strides(const std::vector<int64_t>& sizes,
                                         size_t item_size) {
    std::vector<std::ptrdiff_t> result(sizes.size());
    std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(item_size);
    for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
        result[static_cast<size_t>(i)] = stride;
        stride *= sizes[static_cast<size_t>(i)];
    }
    return result;
}

pocketfft::shape_t pocket_shape(const std::vector<int64_t>& sizes) {
    return pocketfft::shape_t(sizes.begin(), sizes.end());
}

std::pair<Tensor, std::vector<int64_t>> move_fft_dims_last(const Tensor& input,
                                                            int64_t first_dim,
                                                            int64_t last_dim) {
    const int64_t ndim = input.dim();
    std::vector<int64_t> permutation;
    permutation.reserve(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != first_dim && i != last_dim) permutation.push_back(i);
    }
    permutation.push_back(first_dim);
    permutation.push_back(last_dim);

    bool identity = true;
    for (int64_t i = 0; i < ndim; ++i) {
        if (permutation[static_cast<size_t>(i)] != i) {
            identity = false;
            break;
        }
    }
    if (identity) return {input, {}};

    Tensor moved = input.permute(permutation).contiguous();
    std::vector<int64_t> inverse(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
        inverse[static_cast<size_t>(permutation[static_cast<size_t>(i)])] = i;
    }
    return {std::move(moved), std::move(inverse)};
}

Tensor finish_fft_layout(Tensor output, const std::vector<int64_t>& inverse) {
    if (inverse.empty()) return output;
    return output.permute(inverse).contiguous();
}

template <typename T>
Tensor materialize_complex(const Tensor& input) {
    using C = complex<T>;
    Tensor source = input.contiguous();
    Tensor output(sizes_of(source), complex_dtype(source.dtype()), source.device());
    const T* source_ptr = static_cast<const T*>(source.data_ptr());
    C* output_ptr = static_cast<C*>(output.data_ptr());
    const int64_t n = source.numel();
    parallel::parallel_for(0, n, parallel::GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            output_ptr[i] = C(source_ptr[i], T(0));
        }
    });
    return output;
}

template <typename T>
Tensor extract_real(const Tensor& input) {
    using C = complex<T>;
    Tensor source = input.contiguous();
    Tensor output(sizes_of(source), real_dtype(source.dtype()), source.device());
    const C* source_ptr = static_cast<const C*>(source.data_ptr());
    T* output_ptr = static_cast<T*>(output.data_ptr());
    const int64_t n = source.numel();
    parallel::parallel_for(0, n, parallel::GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            output_ptr[i] = source_ptr[i].real();
        }
    });
    return output;
}

Tensor promote_complex(const Tensor& input) {
    TP_CHECK(input.dtype() == DType::Float32 || input.dtype() == DType::Float64 ||
                 is_complex(input.dtype()),
             "Unsupported dtype for FFT");
    if (is_complex(input.dtype())) return input.contiguous();
    return input.dtype() == DType::Float64
        ? materialize_complex<double>(input)
        : materialize_complex<float>(input);
}

Tensor resize_fft_plane(const Tensor& input, int64_t height, int64_t width) {
    std::vector<int64_t> input_sizes = sizes_of(input);
    const int64_t input_height = input_sizes[input_sizes.size() - 2];
    const int64_t input_width = input_sizes.back();
    if (input_height == height && input_width == width) return input;
    TP_CHECK(height > 0 && width > 0, "FFT size must be positive");

    std::vector<int64_t> output_sizes = input_sizes;
    output_sizes[output_sizes.size() - 2] = height;
    output_sizes.back() = width;
    const bool needs_zero_fill = height > input_height || width > input_width;
    Tensor output = needs_zero_fill
        ? Tensor::zeros(output_sizes, input.dtype(), input.device())
        : Tensor(output_sizes, input.dtype(), input.device());

    int64_t batch = 1;
    for (size_t i = 0; i + 2 < input_sizes.size(); ++i) batch *= input_sizes[i];
    const int64_t copy_height = std::min(input_height, height);
    const int64_t copy_width = std::min(input_width, width);
    const size_t item_size = input.itemsize();
    const char* source = static_cast<const char*>(input.data_ptr());
    char* destination = static_cast<char*>(output.data_ptr());
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < copy_height; ++row) {
            const int64_t source_offset = (b * input_height + row) * input_width;
            const int64_t destination_offset = (b * height + row) * width;
            std::memcpy(destination + destination_offset * item_size,
                        source + source_offset * item_size,
                        static_cast<size_t>(copy_width) * item_size);
        }
    }
    return output;
}

template <typename T>
Tensor c2c_plane(const Tensor& input, bool forward, FFTNorm norm,
                 int64_t transform_size, const pocketfft::shape_t& axes) {
    using C = complex<T>;
    const std::vector<int64_t> sizes = sizes_of(input);
    Tensor output(sizes, input.dtype(), input.device());
    const auto shape = pocket_shape(sizes);
    const auto strides = byte_strides(sizes, sizeof(C));
    pocketfft::c2c<T>(shape, strides, strides, axes, forward,
                      pocketfft_complex_input<T>(input.data_ptr()),
                      pocketfft_complex_output<T>(output.data_ptr()),
                      norm_factor<T>(norm, transform_size), tensorplay::parallel::get_num_threads());
    return output;
}

template <typename T>
Tensor r2c_plane(const Tensor& input, FFTNorm norm, int64_t transform_size) {
    using C = complex<T>;
    const std::vector<int64_t> input_sizes = sizes_of(input);
    const int64_t width = input_sizes.back();
    std::vector<int64_t> output_sizes = input_sizes;
    output_sizes.back() = width / 2 + 1;
    Tensor output(output_sizes, complex_dtype(input.dtype()), input.device());
    pocketfft::r2c<T>(
        pocket_shape(input_sizes), byte_strides(input_sizes, sizeof(T)),
        byte_strides(output_sizes, sizeof(C)), input_sizes.size() - 1, true,
        static_cast<const T*>(input.data_ptr()),
        pocketfft_complex_output<T>(output.data_ptr()),
        norm_factor<T>(norm, transform_size), tensorplay::parallel::get_num_threads());
    return output;
}

template <typename T>
Tensor c2r_plane(const Tensor& input, int64_t output_width, FFTNorm norm,
                 int64_t transform_size) {
    using C = complex<T>;
    const std::vector<int64_t> input_sizes = sizes_of(input);
    std::vector<int64_t> output_sizes = input_sizes;
    output_sizes.back() = output_width;
    Tensor output(output_sizes, real_dtype(input.dtype()), input.device());
    pocketfft::c2r<T>(
        pocket_shape(output_sizes), byte_strides(input_sizes, sizeof(C)),
        byte_strides(output_sizes, sizeof(T)), output_sizes.size() - 1, false,
        pocketfft_complex_input<T>(input.data_ptr()),
        static_cast<T*>(output.data_ptr()),
        norm_factor<T>(norm, transform_size), tensorplay::parallel::get_num_threads());
    return output;
}

#if defined(USE_MKL)
// Direct 2D contiguous last-2-dims MKL DFTI fast path.
// Eliminates the generic _fft_*_cpu path's duplicate output allocation,
// permute/reshape dispatcher round-trips, heap-allocated PlanKey vectors,
// and shared-descriptor contention via per-worker single-threaded plans.
struct Direct2DDftiDeleter {
    void operator()(DFTI_DESCRIPTOR* d) const {
        if (d != nullptr) DftiFreeDescriptor(&d);
    }
};

enum class Direct2DDftiKind : uint8_t { C2C_Fwd, C2C_Bwd, R2C };

struct Direct2DDftiKey {
    int64_t h = 0;
    int64_t w = 0;
    int64_t batch = 0;
    int32_t norm = 0;
    int32_t nthreads = 1;
    Direct2DDftiKind kind = Direct2DDftiKind::C2C_Fwd;
    bool is_double = false;

    bool operator==(const Direct2DDftiKey& o) const {
        return h == o.h && w == o.w && batch == o.batch &&
               norm == o.norm && nthreads == o.nthreads &&
               kind == o.kind && is_double == o.is_double;
    }
};

class Direct2DDftiCache {
public:
    std::shared_ptr<DFTI_DESCRIPTOR> get(const Direct2DDftiKey& key) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].first == key) {
                if (i != 0) {
                    auto hit = std::move(entries_[i]);
                    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
                    entries_.insert(entries_.begin(), std::move(hit));
                }
                return entries_.front().second;
            }
        }
        return nullptr;
    }

    void put(const Direct2DDftiKey& key, std::shared_ptr<DFTI_DESCRIPTOR> desc) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto& e : entries_) {
            if (e.first == key) return;
        }
        entries_.insert(entries_.begin(), {key, std::move(desc)});
        if (entries_.size() > 32) entries_.pop_back();
    }

private:
    std::mutex mtx_;
    std::vector<std::pair<Direct2DDftiKey, std::shared_ptr<DFTI_DESCRIPTOR>>> entries_;
};

Direct2DDftiCache& direct_2d_dfti_cache() {
    static Direct2DDftiCache* cache = new Direct2DDftiCache();
    return *cache;
}

std::shared_ptr<DFTI_DESCRIPTOR> create_direct_2d_dfti(const Direct2DDftiKey& key) {
    const DFTI_CONFIG_VALUE prec = key.is_double ? DFTI_DOUBLE : DFTI_SINGLE;
    const DFTI_CONFIG_VALUE domain =
        (key.kind == Direct2DDftiKind::R2C) ? DFTI_REAL : DFTI_COMPLEX;
    MKL_LONG dims[2] = {static_cast<MKL_LONG>(key.h), static_cast<MKL_LONG>(key.w)};
    DFTI_DESCRIPTOR* raw = nullptr;
    if (DftiCreateDescriptor(&raw, prec, domain, 2, dims) != DFTI_NO_ERROR) {
        return nullptr;
    }
    std::shared_ptr<DFTI_DESCRIPTOR> created(raw, Direct2DDftiDeleter{});
    const int64_t out_w = (key.kind == Direct2DDftiKind::R2C) ? (key.w / 2 + 1) : key.w;
    const int64_t in_dist = key.h * key.w;
    const int64_t out_dist = key.h * out_w;
    MKL_LONG in_strides[3] = {0, static_cast<MKL_LONG>(key.w), 1};
    MKL_LONG out_strides[3] = {0, static_cast<MKL_LONG>(out_w), 1};
    if (DftiSetValue(created.get(), DFTI_PLACEMENT, DFTI_NOT_INPLACE) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_NUMBER_OF_TRANSFORMS, static_cast<MKL_LONG>(key.batch)) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_INPUT_DISTANCE, static_cast<MKL_LONG>(in_dist)) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_OUTPUT_DISTANCE, static_cast<MKL_LONG>(out_dist)) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_INPUT_STRIDES, in_strides) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_OUTPUT_STRIDES, out_strides) != DFTI_NO_ERROR ||
        DftiSetValue(created.get(), DFTI_THREAD_LIMIT, static_cast<MKL_LONG>(key.nthreads)) != DFTI_NO_ERROR) {
        return nullptr;
    }
    if (domain == DFTI_REAL) {
        if (DftiSetValue(created.get(), DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX) != DFTI_NO_ERROR) {
            return nullptr;
        }
    }
    const auto mode = static_cast<FFTNorm>(key.norm);
    if (mode != FFTNorm::none) {
        const double total = static_cast<double>(key.h) * static_cast<double>(key.w);
        const double sc = (mode == FFTNorm::by_root_n)
            ? (1.0 / std::sqrt(total))
            : (1.0 / total);
        const bool forward = (key.kind != Direct2DDftiKind::C2C_Bwd);
        if (DftiSetValue(created.get(),
                         forward ? DFTI_FORWARD_SCALE : DFTI_BACKWARD_SCALE,
                         sc) != DFTI_NO_ERROR) {
            return nullptr;
        }
    }
    if (DftiCommitDescriptor(created.get()) != DFTI_NO_ERROR) {
        return nullptr;
    }
    return created;
}

bool run_mkl_2d_last2(const Tensor& x, Tensor& out, int64_t h_eff, int64_t w_eff,
                      FFTNorm norm, Direct2DDftiKind kind) {
    if (h_eff < 2 || w_eff < 2 || x.numel() == 0 ||
        !x.is_contiguous() || !out.is_contiguous() || x.dim() < 2) {
        return false;
    }
    const int64_t out_w = (kind == Direct2DDftiKind::R2C) ? (w_eff / 2 + 1) : w_eff;
    if (x.size(x.dim() - 2) != h_eff || x.size(x.dim() - 1) != w_eff ||
        out.size(out.dim() - 2) != h_eff || out.size(out.dim() - 1) != out_w) {
        return false;
    }
    const int64_t in_plane = h_eff * w_eff;
    const int64_t out_plane = h_eff * out_w;
    if (in_plane <= 0 || out_plane <= 0) return false;
    const int64_t batch = x.numel() / in_plane;
    if (batch <= 0) return false;
    const bool is_double = (x.dtype() == DType::Float64 || x.dtype() == DType::ComplexDouble);
    const bool forward = (kind != Direct2DDftiKind::C2C_Bwd);
    const int32_t nthreads = std::max(1, tensorplay::parallel::get_num_threads());
    const bool in_par = tensorplay::parallel::in_parallel_region();

    if (batch >= nthreads && nthreads >= 2 && !in_par &&
        batch <= INT64_MAX / in_plane && batch * in_plane >= 16384) {
        const size_t real_sz = is_double ? sizeof(double) : sizeof(float);
        const size_t in_elem = (kind == Direct2DDftiKind::R2C) ? real_sz : (2 * real_sz);
        const size_t out_elem = 2 * real_sz;
        const char* in_base = static_cast<const char*>(x.data_ptr());
        char* out_base = static_cast<char*>(out.data_ptr());
        std::atomic<bool> failed{false};

        tensorplay::parallel::parallel_for(0, nthreads, 1, [&](int64_t t0, int64_t t1) {
            thread_local std::vector<std::pair<Direct2DDftiKey, std::shared_ptr<DFTI_DESCRIPTOR>>> tl_lru;
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t b0 = (batch * t) / nthreads;
                const int64_t b1 = (batch * (t + 1)) / nthreads;
                const int64_t chunk = b1 - b0;
                if (chunk <= 0) continue;

                Direct2DDftiKey key;
                key.h = h_eff;
                key.w = w_eff;
                key.batch = chunk;
                key.norm = static_cast<int32_t>(norm);
                key.nthreads = 1;
                key.kind = kind;
                key.is_double = is_double;

                DFTI_DESCRIPTOR* desc_raw = nullptr;
                for (size_t i = 0; i < tl_lru.size(); ++i) {
                    if (tl_lru[i].first == key) {
                        desc_raw = tl_lru[i].second.get();
                        if (i != 0) {
                            auto hit = std::move(tl_lru[i]);
                            tl_lru.erase(tl_lru.begin() + static_cast<std::ptrdiff_t>(i));
                            tl_lru.insert(tl_lru.begin(), std::move(hit));
                        }
                        break;
                    }
                }
                if (!desc_raw) {
                    auto created = create_direct_2d_dfti(key);
                    if (!created) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    desc_raw = created.get();
                    tl_lru.insert(tl_lru.begin(), {key, std::move(created)});
                    if (tl_lru.size() > 4) tl_lru.pop_back();
                }

                void* in_ptr = const_cast<void*>(static_cast<const void*>(
                    in_base + static_cast<size_t>(b0 * in_plane) * in_elem));
                void* out_ptr = static_cast<void*>(
                    out_base + static_cast<size_t>(b0 * out_plane) * out_elem);
                const MKL_LONG st = forward
                    ? DftiComputeForward(desc_raw, in_ptr, out_ptr)
                    : DftiComputeBackward(desc_raw, in_ptr, out_ptr);
                if (st != DFTI_NO_ERROR) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
        return !failed.load(std::memory_order_relaxed);
    }

    Direct2DDftiKey key;
    key.h = h_eff;
    key.w = w_eff;
    key.batch = batch;
    key.norm = static_cast<int32_t>(norm);
    key.nthreads = in_par ? 1 : nthreads;
    key.kind = kind;
    key.is_double = is_double;

    struct Tl2DDftiSlot {
        Direct2DDftiKey key;
        std::shared_ptr<DFTI_DESCRIPTOR> desc;
    };
    thread_local Tl2DDftiSlot tl_slot;
    DFTI_DESCRIPTOR* desc_raw = nullptr;
    if (tl_slot.desc && tl_slot.key == key) {
        desc_raw = tl_slot.desc.get();
    } else {
        auto desc = direct_2d_dfti_cache().get(key);
        if (!desc) {
            desc = create_direct_2d_dfti(key);
            if (!desc) return false;
            direct_2d_dfti_cache().put(key, desc);
        }
        tl_slot.key = key;
        tl_slot.desc = std::move(desc);
        desc_raw = tl_slot.desc.get();
    }

    const MKL_LONG st = forward
        ? DftiComputeForward(desc_raw, const_cast<void*>(x.data_ptr()), out.data_ptr())
        : DftiComputeBackward(desc_raw, const_cast<void*>(x.data_ptr()), out.data_ptr());
    return st == DFTI_NO_ERROR;
}
#endif

template <typename T>
Tensor fft2_c2c_impl(const Tensor& self, const FFT2Args& args,
                     FFTNorm norm, bool forward) {
    Tensor input = promote_complex(self);
    auto [moved, inverse] = move_fft_dims_last(input, args.first_dim, args.last_dim);
    Tensor resized = resize_fft_plane(moved, args.first_size, args.last_size);
#if defined(USE_MKL)
    if (resized.is_contiguous() && args.first_size >= 2 && args.last_size >= 2 &&
        resized.numel() > 0) {
        Tensor output = Tensor::empty(sizes_of(resized), resized.dtype(), resized.device());
        if (run_mkl_2d_last2(resized, output, args.first_size, args.last_size, norm,
                             forward ? Direct2DDftiKind::C2C_Fwd : Direct2DDftiKind::C2C_Bwd)) {
            return finish_fft_layout(std::move(output), inverse);
        }
    }
    const std::vector<int64_t> dims{resized.dim() - 2, resized.dim() - 1};
    Tensor output = _fft_c2c_cpu(resized, dims, static_cast<int64_t>(norm), forward);
#else
    const pocketfft::shape_t axes{
        static_cast<size_t>(resized.dim() - 2),
        static_cast<size_t>(resized.dim() - 1)};
    Tensor output = c2c_plane<T>(resized, forward, norm,
                                 args.first_size * args.last_size, axes);
#endif
    return finish_fft_layout(std::move(output), inverse);
}

template <typename T>
Tensor fft2_r2c_impl(const Tensor& self, const FFT2Args& args,
                     FFTNorm norm) {
    TP_CHECK(!is_complex(self.dtype()), "RFFT2 expects a real input");
    TP_CHECK(self.dtype() == DType::Float32 || self.dtype() == DType::Float64,
             "Unsupported real dtype for FFT");
    auto [moved, inverse] = move_fft_dims_last(self.contiguous(),
                                               args.first_dim, args.last_dim);
    Tensor resized = resize_fft_plane(moved, args.first_size, args.last_size);
#if defined(USE_MKL)
    if (resized.is_contiguous() && args.first_size >= 2 && args.last_size >= 2 &&
        resized.numel() > 0) {
        const int64_t out_w = args.last_size / 2 + 1;
        const DType out_dt = complex_dtype(resized.dtype());
        Tensor output;
        if (resized.dim() == 3) {
            output = Tensor::empty({resized.size(0), args.first_size, out_w}, out_dt, resized.device());
        } else if (resized.dim() == 2) {
            output = Tensor::empty({args.first_size, out_w}, out_dt, resized.device());
        } else {
            auto out_sizes = sizes_of(resized);
            out_sizes.back() = out_w;
            output = Tensor::empty(out_sizes, out_dt, resized.device());
        }
        if (run_mkl_2d_last2(resized, output, args.first_size, args.last_size, norm,
                             Direct2DDftiKind::R2C)) {
            return finish_fft_layout(std::move(output), inverse);
        }
    }
    const std::vector<int64_t> dims{resized.dim() - 2, resized.dim() - 1};
    Tensor output = _fft_r2c_cpu(resized, dims, static_cast<int64_t>(norm), /*onesided=*/true);
#else
    const int64_t transform_size = args.first_size * args.last_size;
    Tensor spectrum = r2c_plane<T>(resized, norm, transform_size);
    const pocketfft::shape_t axes{static_cast<size_t>(spectrum.dim() - 2)};
    Tensor output = c2c_plane<T>(spectrum, true, FFTNorm::none, 1, axes);
#endif
    return finish_fft_layout(std::move(output), inverse);
}

template <typename T>
Tensor fft2_c2r_impl(const Tensor& self, const FFT2Args& args,
                     FFTNorm norm) {
    TP_CHECK(is_complex(self.dtype()), "IRFFT2 expects a complex input");
    auto [moved, inverse] = move_fft_dims_last(self.contiguous(),
                                               args.first_dim, args.last_dim);
    Tensor resized = resize_fft_plane(moved, args.first_size, args.last_size / 2 + 1);
#if defined(USE_MKL)
    const std::vector<int64_t> dims{resized.dim() - 2, resized.dim() - 1};
    Tensor output = _fft_c2r_cpu(resized, dims, static_cast<int64_t>(norm), args.last_size);
#else
    const int64_t transform_size = args.first_size * args.last_size;
    const pocketfft::shape_t axes{static_cast<size_t>(resized.dim() - 2)};
    Tensor transformed = c2c_plane<T>(resized, false, FFTNorm::none, 1, axes);
    Tensor output = c2r_plane<T>(transformed, args.last_size, norm, transform_size);
#endif
    return finish_fft_layout(std::move(output), inverse);
}

Tensor resize_fft_support(const Tensor& input, int64_t first_dim,
                          int64_t last_dim, int64_t first_size,
                          int64_t last_size) {
    auto [moved, inverse] = move_fft_dims_last(input.contiguous(), first_dim, last_dim);
    Tensor resized = resize_fft_plane(moved, first_size, last_size);
    return finish_fft_layout(std::move(resized), inverse);
}

template <typename T>
Tensor fft2_c2c_backward_impl(const Tensor& grad, const Tensor& self,
                              const FFT2Args& args, const std::string& norm,
                              bool forward_was) {
    TP_CHECK(is_complex(grad.dtype()), "FFT2 backward expects a complex gradient");
    auto [moved, inverse] = move_fft_dims_last(grad.contiguous(),
                                               args.first_dim, args.last_dim);
    const FFTNorm norm_mode = norm_from_string(norm, forward_was);
#if defined(USE_MKL)
    const std::vector<int64_t> dims{moved.dim() - 2, moved.dim() - 1};
    Tensor transformed = _fft_c2c_cpu(moved, dims, static_cast<int64_t>(norm_mode), !forward_was);
#else
    const pocketfft::shape_t axes{
        static_cast<size_t>(moved.dim() - 2),
        static_cast<size_t>(moved.dim() - 1)};
    const int64_t transform_size = moved.size(-2) * moved.size(-1);
    Tensor transformed = c2c_plane<T>(moved, !forward_was, norm_mode,
                                      transform_size, axes);
#endif
    Tensor output = finish_fft_layout(std::move(transformed), inverse);
    output = resize_fft_support(output, args.first_dim, args.last_dim,
                                self.size(args.first_dim), self.size(args.last_dim));
    return is_complex(self.dtype()) ? output : extract_real<T>(output);
}

template <typename T>
Tensor fft2_rfft_backward_impl(const Tensor& grad, const Tensor& self,
                               const FFT2Args& args, const std::string& norm) {
    TP_CHECK(is_complex(grad.dtype()), "RFFT2 backward expects a complex gradient");
    auto [moved, inverse] = move_fft_dims_last(grad.contiguous(),
                                               args.first_dim, args.last_dim);
    const FFTNorm norm_mode = norm_from_string(norm, true);
#if defined(USE_MKL)
    // Adjoint of real-to-complex RFFT2 on a one-sided spectrum g[..., H, W/2+1]:
    // Re(IFFT2(zero_pad(g))) == IRFFT2(g_scaled, s=(H, W)) where interior
    // last-axis frequency bins 0 < k < (W + 1) / 2 are scaled by 0.5 (DC and
    // even-W Nyquist bins keep weight 1, and _fft_c2r_cpu drops their imag part
    // after the leading C2C pass, matching Re(...) exactly even for non-Hermitian g).
    const int64_t half_w = args.last_size / 2 + 1;
    Tensor half = resize_fft_plane(moved, args.first_size, half_w);
    Tensor scaled(sizes_of(half), half.dtype(), half.device());
    using C = complex<T>;
    const C* src_data = static_cast<const C*>(half.data_ptr());
    C* dst_data = static_cast<C*>(scaled.data_ptr());
    const int64_t interior_end = (args.last_size + 1) / 2;
    const int64_t rows = half.numel() / half_w;
    const int64_t row_grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, half_w));
    parallel::parallel_for(0, rows, row_grain, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const C* srow = src_data + r * half_w;
            C* drow = dst_data + r * half_w;
            drow[0] = srow[0];
            for (int64_t c = 1; c < interior_end; ++c) {
                drow[c] = C(srow[c].real() * T(0.5), srow[c].imag() * T(0.5));
            }
            for (int64_t c = interior_end; c < half_w; ++c) {
                drow[c] = srow[c];
            }
        }
    });
    const std::vector<int64_t> dims{scaled.dim() - 2, scaled.dim() - 1};
    Tensor output = _fft_c2r_cpu(scaled, dims, static_cast<int64_t>(norm_mode), args.last_size);
#else
    Tensor full = resize_fft_plane(moved, args.first_size, args.last_size);
    const pocketfft::shape_t axes{
        static_cast<size_t>(full.dim() - 2),
        static_cast<size_t>(full.dim() - 1)};
    Tensor transformed = c2c_plane<T>(full, false, norm_mode,
                                      args.first_size * args.last_size, axes);
    Tensor output = extract_real<T>(transformed);
#endif
    output = finish_fft_layout(std::move(output), inverse);
    return resize_fft_support(output, args.first_dim, args.last_dim,
                              self.size(args.first_dim), self.size(args.last_dim));
}

template <typename T>
Tensor fft2_irfft_backward_impl(const Tensor& grad, const Tensor& self,
                                const FFT2Args& args, const std::string& norm) {
    TP_CHECK(!is_complex(grad.dtype()), "IRFFT2 backward expects a real gradient");
    Tensor spectrum = fft2_r2c_impl<T>(grad, args,
                                       norm_from_string(norm, false));
    auto [moved, inverse] = move_fft_dims_last(spectrum, args.first_dim,
                                               args.last_dim);
    Tensor resized = resize_fft_plane(moved, self.size(args.first_dim),
                                      self.size(args.last_dim));
    using C = complex<T>;
    C* data = static_cast<C*>(resized.data_ptr());
    const int64_t width = resized.size(-1);
    const int64_t interior_end = std::min<int64_t>(width, (args.last_size + 1) / 2);
    const int64_t count = resized.numel();
    if (width > 1 && interior_end > 1 && count > 0) {
        const int64_t rows = count / width;
        const int64_t row_grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, width));
        parallel::parallel_for(0, rows, row_grain, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                T* row_f = reinterpret_cast<T*>(data + r * width);
                const int64_t end_f = interior_end * 2;
                #if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
                #pragma omp simd
                #endif
                for (int64_t i = 2; i < end_f; ++i) {
                    row_f[i] *= T(2);
                }
            }
        });
    }
    return finish_fft_layout(std::move(resized), inverse);
}

}  // namespace

Tensor fft_fft2_cpu(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                   const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return self.dtype() == DType::ComplexDouble || self.dtype() == DType::Float64
        ? fft2_c2c_impl<double>(self, args, norm_from_string(norm, true), true)
        : fft2_c2c_impl<float>(self, args, norm_from_string(norm, true), true);
}

Tensor fft_ifft2_cpu(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                    const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return self.dtype() == DType::ComplexDouble || self.dtype() == DType::Float64
        ? fft2_c2c_impl<double>(self, args, norm_from_string(norm, false), false)
        : fft2_c2c_impl<float>(self, args, norm_from_string(norm, false), false);
}

Tensor fft_rfft2_cpu(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                    const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return self.dtype() == DType::Float64
        ? fft2_r2c_impl<double>(self, args, norm_from_string(norm, true))
        : fft2_r2c_impl<float>(self, args, norm_from_string(norm, true));
}

Tensor fft_irfft2_cpu(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                     const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, true);
    return self.dtype() == DType::ComplexDouble
        ? fft2_c2r_impl<double>(self, args, norm_from_string(norm, false))
        : fft2_c2r_impl<float>(self, args, norm_from_string(norm, false));
}

Tensor fft_fft2_backward_cpu(const Tensor& grad, const Tensor& self,
                             const std::optional<std::vector<int64_t>>& s,
                             const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return grad.dtype() == DType::ComplexDouble
        ? fft2_c2c_backward_impl<double>(grad, self, args, norm, true)
        : fft2_c2c_backward_impl<float>(grad, self, args, norm, true);
}

Tensor fft_ifft2_backward_cpu(const Tensor& grad, const Tensor& self,
                              const std::optional<std::vector<int64_t>>& s,
                              const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return grad.dtype() == DType::ComplexDouble
        ? fft2_c2c_backward_impl<double>(grad, self, args, norm, false)
        : fft2_c2c_backward_impl<float>(grad, self, args, norm, false);
}

Tensor fft_rfft2_backward_cpu(const Tensor& grad, const Tensor& self,
                              const std::optional<std::vector<int64_t>>& s,
                              const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, false);
    return grad.dtype() == DType::ComplexDouble
        ? fft2_rfft_backward_impl<double>(grad, self, args, norm)
        : fft2_rfft_backward_impl<float>(grad, self, args, norm);
}

Tensor fft_irfft2_backward_cpu(const Tensor& grad, const Tensor& self,
                               const std::optional<std::vector<int64_t>>& s,
                               const std::vector<int64_t>& dim, const std::string& norm) {
    const FFT2Args args = canonicalize_fft2(self, s, dim, true);
    return grad.dtype() == DType::Float64
        ? fft2_irfft_backward_impl<double>(grad, self, args, norm)
        : fft2_irfft_backward_impl<float>(grad, self, args, norm);
}

TENSORPLAY_LIBRARY_IMPL(CPU, Spectral2DKernels) {
    m.impl("fft_fft2", fft_fft2_cpu);
    m.impl("fft_ifft2", fft_ifft2_cpu);
    m.impl("fft_rfft2", fft_rfft2_cpu);
    m.impl("fft_irfft2", fft_irfft2_cpu);
    m.impl("fft_fft2_backward", fft_fft2_backward_cpu);
    m.impl("fft_ifft2_backward", fft_ifft2_backward_cpu);
    m.impl("fft_rfft2_backward", fft_rfft2_backward_cpu);
    m.impl("fft_irfft2_backward", fft_irfft2_backward_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
