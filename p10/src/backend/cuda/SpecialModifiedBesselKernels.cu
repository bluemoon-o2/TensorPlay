// Special unary CUDA kernels: the modified Bessel functions and their
// scaled and exponentially weighted forms.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>

namespace tensorplay::cuda {
namespace {

using special_detail::typed_math_cuda;
using tensorplay::special_math::airy_ai_forward;
using tensorplay::special_math::bessel_j0_forward;
using tensorplay::special_math::bessel_j1_forward;
using tensorplay::special_math::bessel_y0_forward;
using tensorplay::special_math::bessel_y1_forward;
using tensorplay::special_math::calc_entr;
using tensorplay::special_math::calc_erfcx;
using tensorplay::special_math::calc_i0e;
using tensorplay::special_math::calc_i1e;
using tensorplay::special_math::calc_log_ndtr;
using tensorplay::special_math::calc_ndtr;
using tensorplay::special_math::calc_ndtri;
using tensorplay::special_math::calc_polygamma;
using tensorplay::special_math::modified_bessel_i0_forward;
using tensorplay::special_math::modified_bessel_i1_forward;
using tensorplay::special_math::modified_bessel_k0_forward;
using tensorplay::special_math::modified_bessel_k1_forward;
using tensorplay::special_math::scaled_modified_bessel_k0_forward;
using tensorplay::special_math::scaled_modified_bessel_k1_forward;
using tensorplay::special_math::spherical_bessel_j0_forward;

template <int N>
__device__ inline float chbevl_f32(float x, const float (&c)[N]) {
    float b0 = c[0];
    float b1 = 0.0f;
    float b2 = 0.0f;
    #pragma unroll
    for (int i = 1; i < N; ++i) {
        b2 = b1;
        b1 = b0;
        b0 = x * b1 - b2 + c[i];
    }
    return 0.5f * (b0 - b2);
}

__device__ inline float mbessel_i0e_f32(float v) {
    static constexpr float kA[30] = {
        -4.41534164647933937950e-18f, +3.33079451882223809783e-17f,
        -2.43127984654795469359e-16f, +1.71539128555513303061e-15f,
        -1.16853328779934516808e-14f, +7.67618549860493561688e-14f,
        -4.85644678311192946090e-13f, +2.95505266312963983461e-12f,
        -1.72682629144155570723e-11f, +9.67580903537323691224e-11f,
        -5.18979560163526290666e-10f, +2.65982372468238665035e-09f,
        -1.30002500998624804212e-08f, +6.04699502254191894932e-08f,
        -2.67079385394061173391e-07f, +1.11738753912010371815e-06f,
        -4.41673835845875056359e-06f, +1.64484480707288970893e-05f,
        -5.75419501008210370398e-05f, +1.88502885095841655729e-04f,
        -5.76375574538582365885e-04f, +1.63947561694133579842e-03f,
        -4.32430999505057594430e-03f, +1.05464603945949983183e-02f,
        -2.37374148058994688156e-02f, +4.93052842396707084878e-02f,
        -9.49010970480476444210e-02f, +1.71620901522208775349e-01f,
        -3.04682672343198398683e-01f, +6.76795274409476084995e-01f,
    };
    static constexpr float kB[25] = {
        -7.23318048787475395456e-18f, -4.83050448594418207126e-18f,
        +4.46562142029675999901e-17f, +3.46122286769746109310e-17f,
        -2.82762398051658348494e-16f, -3.42548561967721913462e-16f,
        +1.77256013305652638360e-15f, +3.81168066935262242075e-15f,
        -9.55484669882830764870e-15f, -4.15056934728722208663e-14f,
        +1.54008621752140982691e-14f, +3.85277838274214270114e-13f,
        +7.18012445138366623367e-13f, -1.79417853150680611778e-12f,
        -1.32158118404477131188e-11f, -3.14991652796324136454e-11f,
        +1.18891471078464383424e-11f, +4.94060238822496958910e-10f,
        +3.39623202570838634515e-09f, +2.26666899049817806459e-08f,
        +2.04891858946906374183e-07f, +2.89137052083475648297e-06f,
        +6.88975834691682398426e-05f, +3.36911647825569408990e-03f,
        +8.04490411014108831608e-01f,
    };
    const float x = ::fabsf(v);
    if (x <= 8.0f) {
        return chbevl_f32(x * 0.5f - 2.0f, kA);
    }
    return chbevl_f32(32.0f / x - 2.0f, kB) / ::sqrtf(x);
}

__device__ inline float mbessel_i0_f32(float v) {
    return ::expf(::fabsf(v)) * mbessel_i0e_f32(v);
}

__device__ inline float mbessel_i1e_f32(float v) {
    static constexpr float kA[29] = {
        +2.77791411276104639959e-18f, -2.11142121435816608115e-17f,
        +1.55363195773620046921e-16f, -1.10559694773538630805e-15f,
        +7.60068429473540693410e-15f, -5.04218550472791168711e-14f,
        +3.22379336594557470981e-13f, -1.98397439776494371520e-12f,
        +1.17361862988909016308e-11f, -6.66348972350202774223e-11f,
        +3.62559028155211703701e-10f, -1.88724975172282928790e-09f,
        +9.38153738649577178388e-09f, -4.44505912879632808065e-08f,
        +2.00329475355213526229e-07f, -8.56872026469545474066e-07f,
        +3.47025130813767847674e-06f, -1.32731636560394358279e-05f,
        +4.78156510755005422638e-05f, -1.61760815825896745588e-04f,
        +5.12285956168575772895e-04f, -1.51357245063125314899e-03f,
        +4.15642294431288815669e-03f, -1.05640848946261981558e-02f,
        +2.47264490306265168283e-02f, -5.29459812080949914269e-02f,
        +1.02643658689847095384e-01f, -1.76416518357834055153e-01f,
        +2.52587186443633654823e-01f,
    };
    static constexpr float kB[25] = {
        +7.51729631084210481353e-18f, +4.41434832307170791151e-18f,
        -4.65030536848935832153e-17f, -3.20952592199342395980e-17f,
        +2.96262899764595013876e-16f, +3.30820231092092828324e-16f,
        -1.88035477551078244854e-15f, -3.81440307243700780478e-15f,
        +1.04202769841288027642e-14f, +4.27244001671195135429e-14f,
        -2.10154184277266431302e-14f, -4.08355111109219731823e-13f,
        -7.19855177624590851209e-13f, +2.03562854414708950722e-12f,
        +1.41258074366137813316e-11f, +3.25260358301548823856e-11f,
        -1.89749581235054123450e-11f, -5.58974346219658380687e-10f,
        -3.83538038596423702205e-09f, -2.63146884688951950684e-08f,
        -2.51223623787020892529e-07f, -3.88256480887769039346e-06f,
        -1.10588938762623716291e-04f, -9.76109749136146840777e-03f,
        +7.78576235018280120474e-01f,
    };
    const float x = ::fabsf(v);
    float out;
    if (x <= 8.0f) {
        out = chbevl_f32(x * 0.5f - 2.0f, kA) * x;
    } else {
        out = chbevl_f32(32.0f / x - 2.0f, kB) / ::sqrtf(x);
    }
    return (v < 0.0f) ? -out : out;
}

__device__ inline float mbessel_i1_f32(float v) {
    return ::expf(::fabsf(v)) * mbessel_i1e_f32(v);
}

__device__ inline float mbessel_k0_core_f32(float x, bool scaled) {
    static constexpr float kA[10] = {
        +1.37446543561352307156e-16f, +4.25981614279661018399e-14f,
        +1.03496952576338420167e-11f, +1.90451637722020886025e-09f,
        +2.53479107902614945675e-07f, +2.28621210311945178607e-05f,
        +1.26461541144692592338e-03f, +3.59799365153615016266e-02f,
        +3.44289899924628486886e-01f, -5.35327393233902768720e-01f,
    };
    static constexpr float kB[25] = {
        +5.30043377268626276149e-18f, -1.64758043015242134646e-17f,
        +5.21039150503902756861e-17f, -1.67823109680541210385e-16f,
        +5.51205597852431940784e-16f, -1.84859337734377901440e-15f,
        +6.34007647740507060557e-15f, -2.22751332699166985548e-14f,
        +8.03289077536357521100e-14f, -2.98009692317273043925e-13f,
        +1.14034058820847496303e-12f, -4.51459788337394416547e-12f,
        +1.85594911495471785253e-11f, -7.95748924447710747776e-11f,
        +3.57739728140030116597e-10f, -1.69753450938905987466e-09f,
        +8.57403401741422608519e-09f, -4.66048989768794782956e-08f,
        +2.76681363944501510342e-07f, -1.83175552271911948767e-06f,
        +1.39498137188764993662e-05f, -1.28495495816278026384e-04f,
        +1.56988388573005337491e-03f, -3.14481013119645005427e-02f,
        +2.44030308206595545468e+00f,
    };
    if (x == 0.0f) return std::numeric_limits<float>::infinity();
    if (x < 0.0f) return std::numeric_limits<float>::quiet_NaN();
    if (x <= 2.0f) {
        const float poly = chbevl_f32(x * x - 2.0f, kA);
        const float base = poly - ::logf(0.5f * x) * mbessel_i0_f32(x);
        return scaled ? base * ::expf(x) : base;
    }
    const float tail = chbevl_f32(8.0f / x - 2.0f, kB) / ::sqrtf(x);
    return scaled ? tail : ::expf(-x) * tail;
}

__device__ inline float mbessel_k1_core_f32(float x, bool scaled) {
    static constexpr float kA[11] = {
        -7.02386347938628759343e-18f, -2.42744985051936593393e-15f,
        -6.66690169419932900609e-13f, -1.41148839263352776110e-10f,
        -2.21338763073472585583e-08f, -2.43340614156596823496e-06f,
        -1.73028895751305206302e-04f, -6.97572385963986435018e-03f,
        -1.22611180822657148235e-01f, -3.53155960776544875667e-01f,
        +1.52530022733894777053e+00f,
    };
    static constexpr float kB[25] = {
        -5.75674448366501715755e-18f, +1.79405087314755922667e-17f,
        -5.68946255844285935196e-17f, +1.83809354436663880070e-16f,
        -6.05704724837331885336e-16f, +2.03870316562433424052e-15f,
        -7.01983709041831346144e-15f, +2.47715442448130437068e-14f,
        -8.97670518232499435011e-14f, +3.34841966607842919884e-13f,
        -1.28917396095102890680e-12f, +5.13963967348173025100e-12f,
        -2.12996783842756842877e-11f, +9.21831518760500529508e-11f,
        -4.19035475934189648750e-10f, +2.01504975519703286596e-09f,
        -1.03457624656780970260e-08f, +5.74108412545004946722e-08f,
        -3.50196060308781257119e-07f, +2.40648494783721712015e-06f,
        -1.93619797416608296024e-05f, +1.95215518471351631108e-04f,
        -2.85781685962277938680e-03f, +1.03923736576817238437e-01f,
        +2.72062619048444266945e+00f,
    };
    if (x == 0.0f) return std::numeric_limits<float>::infinity();
    if (x < 0.0f) return std::numeric_limits<float>::quiet_NaN();
    if (x <= 2.0f) {
        const float poly = chbevl_f32(x * x - 2.0f, kA);
        const float base = ::logf(0.5f * x) * mbessel_i1_f32(x) + poly / x;
        return scaled ? base * ::expf(x) : base;
    }
    const float tail = chbevl_f32(8.0f / x - 2.0f, kB) / ::sqrtf(x);
    return scaled ? tail : ::expf(-x) * tail;
}

struct ModifiedBesselI0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i0_forward(x); }
    __device__ float operator()(float x) const { return mbessel_i0_f32(x); }
};
struct ModifiedBesselI1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i1_forward(x); }
    __device__ float operator()(float x) const { return mbessel_i1_f32(x); }
};
struct ModifiedBesselK0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_k0_forward(x); }
    __device__ float operator()(float x) const { return mbessel_k0_core_f32(x, false); }
};
struct ModifiedBesselK1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_k1_forward(x); }
    __device__ float operator()(float x) const { return mbessel_k1_core_f32(x, false); }
};
struct ScaledModifiedBesselK0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return scaled_modified_bessel_k0_forward(x); }
    __device__ float operator()(float x) const { return mbessel_k0_core_f32(x, true); }
};
struct ScaledModifiedBesselK1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return scaled_modified_bessel_k1_forward(x); }
    __device__ float operator()(float x) const { return mbessel_k1_core_f32(x, true); }
};
struct I0eFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_i0e(x); }
    __device__ float operator()(float x) const { return mbessel_i0e_f32(x); }
};
struct I1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return modified_bessel_i1_forward(x); }
    __device__ float operator()(float x) const { return mbessel_i1_f32(x); }
};
struct I1eFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_i1e(x); }
    __device__ float operator()(float x) const { return mbessel_i1e_f32(x); }
};

Tensor modified_bessel_i0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselI0Fn{});
}
Tensor modified_bessel_i1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselI1Fn{});
}
Tensor modified_bessel_k0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselK0Fn{});
}
Tensor modified_bessel_k1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ModifiedBesselK1Fn{});
}
Tensor scaled_modified_bessel_k0_cuda(const Tensor& self) {
    return typed_math_cuda(self, ScaledModifiedBesselK0Fn{});
}
Tensor scaled_modified_bessel_k1_cuda(const Tensor& self) {
    return typed_math_cuda(self, ScaledModifiedBesselK1Fn{});
}
Tensor i0e_cuda(const Tensor& self) {
    return typed_math_cuda(self, I0eFn{});
}
Tensor i1_cuda(const Tensor& self) {
    return typed_math_cuda(self, I1Fn{});
}
Tensor i1e_cuda(const Tensor& self) {
    return typed_math_cuda(self, I1eFn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("modified_bessel_i0", modified_bessel_i0_cuda);
    m.impl("modified_bessel_i1", modified_bessel_i1_cuda);
    m.impl("modified_bessel_k0", modified_bessel_k0_cuda);
    m.impl("modified_bessel_k1", modified_bessel_k1_cuda);
    m.impl("scaled_modified_bessel_k0", scaled_modified_bessel_k0_cuda);
    m.impl("scaled_modified_bessel_k1", scaled_modified_bessel_k1_cuda);
    m.impl("i0e", i0e_cuda);
    m.impl("i1", i1_cuda);
    m.impl("i1e", i1e_cuda);
}

}  // namespace tensorplay::cuda
