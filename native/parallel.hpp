#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace mcpricing {

// Runs work(0), ..., work(tasks - 1), each once and in any order, on up to `threads` threads
// including the caller's. The first exception stops the hand-out of tasks and is rethrown here
// after every thread has been joined. If the system refuses a thread, fewer are used.
// `start` creates a thread from a callable; the tests replace it.
template <typename Work, typename Start>
void parallel_for(uint64_t tasks, int threads, const Work& work, const Start& start) {
    std::atomic<uint64_t> next{0};
    std::exception_ptr error;
    std::mutex guard;
    const auto worker = [&]() noexcept {
        try {
            for (uint64_t i; (i = next.fetch_add(1)) < tasks;) work(i);
        } catch (...) {
            next = tasks;
            const std::lock_guard<std::mutex> lock(guard);
            if (!error) error = std::current_exception();
        }
    };
    const uint64_t helpers = std::min<uint64_t>(threads > 1 ? threads - 1 : 0, tasks > 0 ? tasks - 1 : 0);
    struct JoinGuard {
        std::vector<std::thread> pool;
        ~JoinGuard() {
            for (auto& thread : pool) {
                if (thread.joinable()) thread.join();
            }
        }
    } guard_pool;
    guard_pool.pool.reserve(static_cast<size_t>(helpers));
    for (uint64_t t = 0; t < helpers; ++t) {
        try {
            guard_pool.pool.push_back(start(worker));
        } catch (const std::system_error&) {
            break;
        }
    }
    worker();
    for (auto& thread : guard_pool.pool) thread.join();
    if (error) std::rethrow_exception(error);
}

template <typename Work>
void parallel_for(uint64_t tasks, int threads, const Work& work) {
    parallel_for(tasks, threads, work, [](const auto& worker) { return std::thread(worker); });
}

}  // namespace mcpricing
