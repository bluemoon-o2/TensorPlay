// Name-to-handle lookup only. Registration, name construction and thread
// startup are outside the measured interval. Both registries receive the
// same additional names, on top of their built-in operator populations.
#include "Dispatcher.h"
#include <ATen/core/dispatch/Dispatcher.h>

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template <class Lookup>
double measure(int threads, std::size_t calls, const std::vector<std::size_t>& order,
               const Lookup& lookup) {
    std::barrier ready(threads + 1);
    std::barrier start(threads + 1);
    std::barrier done(threads + 1);
    std::vector<std::thread> workers;
    std::vector<std::uintptr_t> checksums(threads);
    const auto mask = order.size() - 1;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            std::uintptr_t sum = 0;
            const auto offset = t * order.size() / threads;
            ready.arrive_and_wait();
            start.arrive_and_wait();
            for (std::size_t i = 0; i < calls; ++i) {
                sum += reinterpret_cast<std::uintptr_t>(lookup(order[(offset + i) & mask]));
            }
            checksums[t] = sum;
            done.arrive_and_wait();
        });
    }
    ready.arrive_and_wait();
    const auto begin = Clock::now();
    start.arrive_and_wait();
    done.arrive_and_wait();
    const auto elapsed = Clock::now() - begin;
    for (auto& worker : workers) worker.join();
    if (std::find(checksums.begin(), checksums.end(), 0) != checksums.end()) {
        throw std::runtime_error("invalid handle checksum");
    }
    return std::chrono::duration<double, std::nano>(elapsed).count() / calls / threads;
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const auto n = samples.size();
    return (samples[(n - 1) / 2] + samples[n / 2]) * 0.5;
}
} // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::stoi(argv[1]) : 9;
    const int calls = argc > 2 ? std::stoi(argv[2]) : 131072;
    if (rounds < 1 || calls < 1) return 2;
    auto& local = tensorplay::Dispatcher::singleton();
    auto& reference = c10::Dispatcher::singleton();
    std::cerr << "Initial operator counts " << local.operator_names().size()
              << " / " << reference.getAllOpNames().size() << '\n';
    std::vector<c10::OperatorName> names;
    std::vector<c10::RegistrationHandleRAII> registrations;
    const auto lookup_local = [&](std::size_t i) {
        return local.findHandle(names[i].name).name();
    };
    const auto lookup_reference = [&](std::size_t i) {
        auto handle = reference.findOp(names[i]);
        return handle ? handle->operator_name().name.c_str() : nullptr;
    };
    std::mt19937 rng(12345);
    std::cout << "added_names,threads,calls_per_thread,local_ns,reference_ns,speedup\n";
    for (std::size_t n : {32, 512, 1024, 4096, 8192, 32768}) {
        for (auto i = names.size(); i < n; ++i) {
            names.emplace_back("lookup_bench::operator_" + std::to_string(i), "");
            local.findHandle(names.back().name);
            registrations.push_back(reference.registerName(names.back()));
        }
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (auto i : order) {
            auto* other = lookup_reference(i);
            if (!other || names[i].name != other || names[i].name != lookup_local(i)) {
                throw std::runtime_error("lookup returned the wrong operator");
            }
        }
        for (int threads : {1, 4}) {
            std::vector<double> a, b;
            for (int r = 0; r < rounds; ++r) {
                if (r % 2 == 0) a.push_back(measure(threads, calls, order, lookup_local));
                b.push_back(measure(threads, calls, order, lookup_reference));
                if (r % 2 != 0) a.push_back(measure(threads, calls, order, lookup_local));
            }
            const double local_ns = median(a);
            const double ref_ns = median(b);
            std::cout << n << ',' << threads << ',' << calls << ',' << local_ns
                      << ',' << ref_ns << ',' << ref_ns / local_ns << std::endl;
        }
    }
}
