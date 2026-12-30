// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Zero-Python standalone CLI runner for inspecting and benchmarking .play v2
// model archives on Android (via adb shell) or edge Linux devices.

#include "tensorplay/play/c_api.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.play> [--iters N]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    int iters = 0;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        }
    }

    uint32_t major = 0, minor = 0;
    tp_play_abi_version(&major, &minor);

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(TP_PlayOpenOptions);
    opts.device_preference = TP_PLAY_DEVICE_CPU;
    opts.device_index = 0;
    opts.verify_crc32 = 1;

    TP_PlayHandle handle = nullptr;
    TP_PlayStatus st = tp_play_open(path, &opts, &handle);
    if (st != TP_PLAY_OK || !handle) {
        std::fprintf(stderr, "tp_play_open failed (status=%d): %s\n",
                     st, tp_play_last_error());
        return 1;
    }

    TP_PlayInfo info{};
    tp_play_get_info(handle, &info);
    std::printf(
        "TensorPlay .play ABI %u.%u | model=%s | target=%s | size=%llu B | "
        "mmap=%d | inputs=%d | outputs=%d | constants=%d\n",
        major, minor, info.model_name, info.target_id,
        static_cast<unsigned long long>(info.total_file_size),
        info.zero_copy_mmap, info.num_inputs, info.num_outputs,
        info.num_constants);

    if (iters > 0 && info.num_inputs > 0 && info.num_outputs > 0) {
        std::vector<std::vector<uint8_t>> in_bufs(info.num_inputs);
        std::vector<const void*> in_ptrs(info.num_inputs, nullptr);
        for (int i = 0; i < info.num_inputs; ++i) {
            TP_PlaySlotInfo slot{};
            if (tp_play_get_input_slot(handle, i, &slot) != TP_PLAY_OK || slot.nbytes <= 0) {
                std::fprintf(stderr, "input slot %d is dynamic or invalid\n", i);
                tp_play_close(handle);
                return 1;
            }
            in_bufs[i].assign(static_cast<size_t>(slot.nbytes), 0);
            in_ptrs[i] = in_bufs[i].data();
        }
        std::vector<std::vector<uint8_t>> out_bufs(info.num_outputs);
        std::vector<void*> out_ptrs(info.num_outputs, nullptr);
        for (int i = 0; i < info.num_outputs; ++i) {
            TP_PlaySlotInfo slot{};
            if (tp_play_get_output_slot(handle, i, &slot) != TP_PLAY_OK || slot.nbytes <= 0) {
                std::fprintf(stderr, "output slot %d is dynamic or invalid\n", i);
                tp_play_close(handle);
                return 1;
            }
            out_bufs[i].assign(static_cast<size_t>(slot.nbytes), 0);
            out_ptrs[i] = out_bufs[i].data();
        }

        // Warmup
        if (tp_play_run(handle, in_ptrs.data(), out_ptrs.data(), nullptr, nullptr) != TP_PLAY_OK) {
            std::fprintf(stderr, "warmup tp_play_run failed: %s\n", tp_play_last_error());
            tp_play_close(handle);
            return 1;
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (tp_play_run(handle, in_ptrs.data(), out_ptrs.data(), nullptr, nullptr) != TP_PLAY_OK) {
                std::fprintf(stderr, "tp_play_run failed: %s\n", tp_play_last_error());
                tp_play_close(handle);
                return 1;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("Benchmark (%d iters): %.4f ms/iter\n", iters, ms);
    }

    tp_play_close(handle);
    return 0;
}
