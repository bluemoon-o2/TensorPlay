// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// JNI bridge exposing TensorPlay's zero-Python .play C11 runtime to Android
// (Kotlin/Java) applications via org.tensorplay.play.PlaySession.

#include "tensorplay/play/c_api.h"

#include <jni.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define TP_JNI_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TensorPlay", __VA_ARGS__)
#else
#define TP_JNI_LOGE(...) ((void)0)
#endif

namespace {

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
    uint32_t major = 0;
    uint32_t minor = 0;
    tp_play_abi_version(&major, &minor);
    std::string version = std::to_string(major) + "." + std::to_string(minor);
    return to_jstring(env, version.c_str());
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

JNIEXPORT void JNICALL
Java_org_tensorplay_play_PlaySession_nativeClose(JNIEnv*, jclass, jlong raw_handle) {
    TP_PlayHandle handle = to_handle(raw_handle);
    if (handle) {
        tp_play_close(handle);
    }
}

}  // extern "C"
