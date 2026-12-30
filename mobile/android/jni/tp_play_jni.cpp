// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// JNI bridge exposing TensorPlay's zero-Python .play C11 runtime + W^X-safe
// pre-linked mobile Q4_0 microkernels to Android (Java/Kotlin) applications
// via org.tensorplay.play.PlaySession.

#include "tensorplay/play/c_api.h"
#include "tp_microtensor.hpp"

#include <jni.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define TP_JNI_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TensorPlay", __VA_ARGS__)
#else
#define TP_JNI_LOGE(...) ((void)0)
#endif

namespace {

// Pre-linked W^X-safe Q4_0 SwiGLU MLP kernel (H=512, I=1408) for Android API 29+
// apps where SELinux blocks dlopen() from writable app cache directories.
namespace builtin_swiglu_q4_512_1408 {
constexpr int kH = 512;
constexpr int kI = 1408;
const float* g_rms_w = nullptr;
const uint8_t* g_w_gu_q = nullptr;
const float* g_w_gu_s = nullptr;
const uint8_t* g_w_dn_q = nullptr;
const float* g_w_dn_s = nullptr;
alignas(64) thread_local float g_scratch[kH + kI];

int set_constants(const void* const* constants) {
    if (!constants) return -1;
    g_rms_w = static_cast<const float*>(constants[0]);
    g_w_gu_q = static_cast<const uint8_t*>(constants[1]);
    g_w_gu_s = static_cast<const float*>(constants[2]);
    g_w_dn_q = static_cast<const uint8_t*>(constants[3]);
    g_w_dn_s = static_cast<const float*>(constants[4]);
    return 0;
}

int entry(const void* const* inputs, void* const* outputs, const long*) {
    if (!inputs || !outputs || !g_rms_w || !g_w_gu_q || !g_w_gu_s || !g_w_dn_q || !g_w_dn_s) {
        return -1;
    }
    const float* x = static_cast<const float*>(inputs[0]);
    float* out = static_cast<float*>(outputs[0]);
    tensorplay::edge::swiglu_mlp_q4_0_f32<kH, kI>(
        x, g_rms_w, g_w_gu_q, g_w_gu_s, g_w_dn_q, g_w_dn_s,
        g_scratch, g_scratch + kH, out, 1e-6f, true);
    return 0;
}
}  // namespace builtin_swiglu_q4_512_1408

void ensure_builtins_registered() {
    static std::once_flag once;
    std::call_once(once, []() {
        tp_play_register_builtin_kernel(
            "swiglu_q4_0_512_1408",
            builtin_swiglu_q4_512_1408::set_constants,
            builtin_swiglu_q4_512_1408::entry);
    });
}

jstring to_jstring(JNIEnv* env, const char* text) {
    return env->NewStringUTF(text ? text : "");
}

std::string from_jstring(JNIEnv* env, jstring value) {
    if (!value) return {};
    const char* raw = env->GetStringUTFChars(value, nullptr);
    if (!raw) return {};
    std::string out(raw);
    env->ReleaseStringUTFChars(value, raw);
    return out;
}

void throw_runtime_error(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls) {
        env->ThrowNew(cls, msg.c_str());
    }
}

TP_PlayHandle to_handle(jlong raw) {
    return reinterpret_cast<TP_PlayHandle>(static_cast<intptr_t>(raw));
}

jlong from_handle(TP_PlayHandle handle) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(handle));
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_tensorplay_play_PlaySession_nativeAbiVersion(JNIEnv* env, jclass) {
    ensure_builtins_registered();
    uint32_t major = 0;
    uint32_t minor = 0;
    tp_play_abi_version(&major, &minor);
    std::string version = std::to_string(major) + "." + std::to_string(minor);
    return to_jstring(env, version.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_tensorplay_play_PlaySession_nativeGetIsaTag(JNIEnv* env, jclass) {
    return to_jstring(env, TP_EDGE_ISA);
}

JNIEXPORT jstring JNICALL
Java_org_tensorplay_play_PlaySession_nativeLastError(JNIEnv* env, jclass) {
    return to_jstring(env, tp_play_last_error());
}

JNIEXPORT void JNICALL
Java_org_tensorplay_play_PlaySession_nativeSetCacheDir(
    JNIEnv* env, jclass, jstring cache_dir) {
    std::string dir = from_jstring(env, cache_dir);
    if (!dir.empty()) {
        setenv("TP_PLAY_CACHE_DIR", dir.c_str(), 1);
    }
}

JNIEXPORT jlong JNICALL
Java_org_tensorplay_play_PlaySession_nativeOpen(
    JNIEnv* env,
    jclass,
    jstring path,
    jstring model_name,
    jboolean verify_crc32) {
    ensure_builtins_registered();
    std::string path_str = from_jstring(env, path);
    std::string model_str = from_jstring(env, model_name);

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(TP_PlayOpenOptions);
    opts.model_name = model_str.empty() ? nullptr : model_str.c_str();
    opts.device_preference = TP_PLAY_DEVICE_CPU;
    opts.device_index = 0;
    opts.verify_crc32 = verify_crc32 ? 1 : 0;

    TP_PlayHandle handle = nullptr;
    TP_PlayStatus st = tp_play_open(path_str.c_str(), &opts, &handle);
    if (st != TP_PLAY_OK || !handle) {
        std::string err = std::string("tp_play_open failed (status=") +
                          std::to_string(st) + "): " + tp_play_last_error();
        TP_JNI_LOGE("%s", err.c_str());
        throw_runtime_error(env, err);
        return 0;
    }
    return from_handle(handle);
}

JNIEXPORT jlong JNICALL
Java_org_tensorplay_play_PlaySession_nativeOpenFromBytes(
    JNIEnv* env,
    jclass,
    jbyteArray bytes,
    jstring model_name,
    jboolean verify_crc32) {
    ensure_builtins_registered();
    if (!bytes) {
        throw_runtime_error(env, "bytes must not be null");
        return 0;
    }
    jsize length = env->GetArrayLength(bytes);
    jbyte* ptr = env->GetByteArrayElements(bytes, nullptr);
    if (!ptr) {
        throw_runtime_error(env, "failed to acquire byte array elements");
        return 0;
    }

    std::string model_str = from_jstring(env, model_name);
    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(TP_PlayOpenOptions);
    opts.model_name = model_str.empty() ? nullptr : model_str.c_str();
    opts.device_preference = TP_PLAY_DEVICE_CPU;
    opts.device_index = 0;
    opts.verify_crc32 = verify_crc32 ? 1 : 0;

    TP_PlayHandle handle = nullptr;
    TP_PlayStatus st = tp_play_open_from_memory(
        ptr, static_cast<size_t>(length), &opts, &handle);
    env->ReleaseByteArrayElements(bytes, ptr, JNI_ABORT);

    if (st != TP_PLAY_OK || !handle) {
        std::string err = std::string("tp_play_open_from_memory failed (status=") +
                          std::to_string(st) + "): " + tp_play_last_error();
        TP_JNI_LOGE("%s", err.c_str());
        throw_runtime_error(env, err);
        return 0;
    }
    return from_handle(handle);
}

JNIEXPORT jstring JNICALL
Java_org_tensorplay_play_PlaySession_nativeGetInfoJson(
    JNIEnv* env, jclass, jlong raw_handle) {
    TP_PlayHandle handle = to_handle(raw_handle);
    TP_PlayInfo info{};
    TP_PlayStatus st = tp_play_get_info(handle, &info);
    if (st != TP_PLAY_OK) {
        throw_runtime_error(env, std::string("tp_play_get_info failed: ") + tp_play_last_error());
        return nullptr;
    }
    std::string json = "{";
    json += "\"format_version\":" + std::to_string(info.format_version) + ",";
    json += "\"total_file_size\":" + std::to_string(info.total_file_size) + ",";
    json += "\"zero_copy_mmap\":" + std::to_string(info.zero_copy_mmap) + ",";
    json += "\"num_inputs\":" + std::to_string(info.num_inputs) + ",";
    json += "\"num_outputs\":" + std::to_string(info.num_outputs) + ",";
    json += "\"num_constants\":" + std::to_string(info.num_constants) + ",";
    json += "\"target_id\":\"" + std::string(info.target_id) + "\",";
    json += "\"model_name\":\"" + std::string(info.model_name) + "\"}";
    return to_jstring(env, json.c_str());
}

JNIEXPORT jlong JNICALL
Java_org_tensorplay_play_PlaySession_nativeGetOutputNumel(
    JNIEnv* env, jclass, jlong raw_handle, jint index) {
    TP_PlayHandle handle = to_handle(raw_handle);
    TP_PlaySlotInfo slot{};
    TP_PlayStatus st = tp_play_get_output_slot(handle, index, &slot);
    if (st != TP_PLAY_OK) {
        throw_runtime_error(env, std::string("tp_play_get_output_slot failed: ") + tp_play_last_error());
        return -1;
    }
    if (slot.nbytes < 0 || slot.itemsize <= 0) {
        return -1;
    }
    return static_cast<jlong>(slot.nbytes / slot.itemsize);
}

JNIEXPORT jfloatArray JNICALL
Java_org_tensorplay_play_PlaySession_nativeRunFloat(
    JNIEnv* env,
    jclass,
    jlong raw_handle,
    jfloatArray input_arr,
    jint output_numel) {
    TP_PlayHandle handle = to_handle(raw_handle);
    if (!handle || !input_arr || output_numel <= 0) {
        throw_runtime_error(env, "invalid handle, input array, or output_numel");
        return nullptr;
    }

    jfloat* in_ptr = env->GetFloatArrayElements(input_arr, nullptr);
    if (!in_ptr) {
        throw_runtime_error(env, "failed to acquire float input array");
        return nullptr;
    }

    std::vector<float> out_buf(static_cast<size_t>(output_numel), 0.0f);
    const void* inputs[1] = {in_ptr};
    void* outputs[1] = {out_buf.data()};
    TP_PlayStatus st = tp_play_run(handle, inputs, outputs, nullptr, nullptr);
    env->ReleaseFloatArrayElements(input_arr, in_ptr, JNI_ABORT);

    if (st != TP_PLAY_OK) {
        std::string err = std::string("tp_play_run failed (status=") +
                          std::to_string(st) + "): " + tp_play_last_error();
        TP_JNI_LOGE("%s", err.c_str());
        throw_runtime_error(env, err);
        return nullptr;
    }

    jfloatArray result = env->NewFloatArray(output_numel);
    if (!result) {
        throw_runtime_error(env, "failed to allocate output float array");
        return nullptr;
    }
    env->SetFloatArrayRegion(result, 0, output_numel, out_buf.data());
    return result;
}

// Runs `warmup` + `iters` native inferences with zero per-step JNI overhead and
// returns a 3-element double[] {mean_ms, p50_ms, min_ms}.
JNIEXPORT jdoubleArray JNICALL
Java_org_tensorplay_play_PlaySession_nativeBenchmarkFloat(
    JNIEnv* env,
    jclass,
    jlong raw_handle,
    jfloatArray input_arr,
    jint output_numel,
    jint warmup,
    jint iters) {
    TP_PlayHandle handle = to_handle(raw_handle);
    if (!handle || !input_arr || output_numel <= 0 || iters <= 0) {
        throw_runtime_error(env, "invalid benchmark arguments");
        return nullptr;
    }
    jfloat* in_ptr = env->GetFloatArrayElements(input_arr, nullptr);
    if (!in_ptr) {
        throw_runtime_error(env, "failed to acquire float input array");
        return nullptr;
    }

    std::vector<float> out_buf(static_cast<size_t>(output_numel), 0.0f);
    const void* inputs[1] = {in_ptr};
    void* outputs[1] = {out_buf.data()};

    for (int i = 0; i < warmup; ++i) {
        TP_PlayStatus st = tp_play_run(handle, inputs, outputs, nullptr, nullptr);
        if (st != TP_PLAY_OK) {
            env->ReleaseFloatArrayElements(input_arr, in_ptr, JNI_ABORT);
            throw_runtime_error(env, std::string("warmup failed: ") + tp_play_last_error());
            return nullptr;
        }
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        TP_PlayStatus st = tp_play_run(handle, inputs, outputs, nullptr, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        if (st != TP_PLAY_OK) {
            env->ReleaseFloatArrayElements(input_arr, in_ptr, JNI_ABORT);
            throw_runtime_error(env, std::string("benchmark failed: ") + tp_play_last_error());
            return nullptr;
        }
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms);
        total_ms += ms;
    }
    env->ReleaseFloatArrayElements(input_arr, in_ptr, JNI_ABORT);

    std::sort(samples.begin(), samples.end());
    double metrics[3] = {
        total_ms / static_cast<double>(iters),
        samples[samples.size() / 2],
        samples.front(),
    };
    jdoubleArray out = env->NewDoubleArray(3);
    if (!out) {
        throw_runtime_error(env, "failed to allocate metrics array");
        return nullptr;
    }
    env->SetDoubleArrayRegion(out, 0, 3, metrics);
    return out;
}

JNIEXPORT void JNICALL
Java_org_tensorplay_play_PlaySession_nativeClose(JNIEnv*, jclass, jlong raw_handle) {
    TP_PlayHandle handle = to_handle(raw_handle);
    if (handle) {
        tp_play_close(handle);
    }
}

}  // extern "C"
