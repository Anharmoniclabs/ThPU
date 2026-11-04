#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace thpu180 {

inline constexpr unsigned group_count = 18;
inline constexpr unsigned tiles_per_group = 8;
inline constexpr unsigned compute_tiles = group_count * tiles_per_group;
inline constexpr unsigned endpoints = compute_tiles + 2 * group_count;

inline constexpr unsigned dispatch_id(unsigned group) { return compute_tiles + 2 * group; }
inline constexpr unsigned completion_id(unsigned group) { return dispatch_id(group) + 1; }

struct GroupReceipt {
    unsigned dispatch_id{}, completion_id{};
    // Counts of owner descriptors / successful returns / published group
    // completions. A valid empty row range or screen bin returns normally;
    // its consumer separately reports zero arithmetic or pixel work.
    std::uint64_t dispatched{}, completed{}, published{};
    unsigned completion_mask{};
};

struct Receipt {
    std::uint64_t command_id{}, elapsed_ns{};
    unsigned workers{}, published_groups{};
    bool success{};
    std::array<GroupReceipt, group_count> groups{};
};

// Each group is exclusively serviced by one pool worker for one command. A
// group expands an input descriptor into its compute queue, then its completion
// controller drains the successful return messages and checks the ownership mask.
// Callbacks write disjoint application-owned output regions. They must not call
// run() recursively on this fabric. No tile carries its own operating-system thread.
class Fabric {
    using Clock = std::chrono::steady_clock;
    struct Group {
        std::uint64_t inbox_command{};
        std::array<unsigned, tiles_per_group> tasks{};
        std::array<unsigned, tiles_per_group> returns{};

        void execute(unsigned index, std::uint64_t command,
                     const std::function<void(unsigned)> &compute,
                     GroupReceipt &receipt) {
            if (inbox_command != command) throw std::logic_error("stale ThPU group command");
            inbox_command = 0;
            receipt.dispatch_id = thpu180::dispatch_id(index);
            receipt.completion_id = thpu180::completion_id(index);
            const unsigned base = index * tiles_per_group;
            for (unsigned lane = 0; lane < tiles_per_group; ++lane)
                tasks[receipt.dispatched++] = base + lane;

            std::exception_ptr error;
            unsigned returned = 0;
            for (unsigned tile : tasks) {
                try {
                    compute(tile);
                    returns[returned++] = tile;
                } catch (...) {
                    if (!error) error = std::current_exception();
                }
            }
            for (unsigned i = 0; i < returned; ++i) {
                receipt.completion_mask |= 1u << (returns[i] - base);
                ++receipt.completed;
            }
            if (error) std::rethrow_exception(error);
            if (receipt.completion_mask != (1u << tiles_per_group) - 1)
                throw std::logic_error("incomplete ThPU group");
            ++receipt.published;
        }
    };

    std::array<Group, group_count> groups_{};
    std::vector<std::thread> workers_;
    std::mutex submit_mutex_;
    mutable std::mutex mutex_;
    std::condition_variable ready_, retired_;
    bool stopping_ = false;
    unsigned next_group_ = group_count, remaining_ = 0;
    std::function<void(unsigned)> compute_;
    std::exception_ptr error_;
    Receipt working_{}, latest_{};

    inline static thread_local unsigned worker_index_ = group_count;

    void service(unsigned slot) {
        worker_index_ = slot;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [this] { return stopping_ || next_group_ < group_count; });
            if (stopping_) return;
            unsigned index = next_group_++;
            lock.unlock();
            std::exception_ptr error;
            try {
                groups_[index].execute(index, working_.command_id, compute_, working_.groups[index]);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            if (error && !error_) error_ = error;
            if (working_.groups[index].published) ++working_.published_groups;
            if (--remaining_ == 0) retired_.notify_one();
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto &worker : workers_) worker.join();
    }

public:
    // Valid only on a pool thread inside its current command. Native kernels
    // can reuse one private FFT plan/scratch buffer per worker across owners.
    static unsigned current_worker_index() { return worker_index_; }

    explicit Fabric(unsigned workers = 3) {
        if (workers < 1 || workers > group_count)
            throw std::invalid_argument("ThPU worker count must be in [1,18]");
        workers_.reserve(workers);
        try {
            for (unsigned i = 0; i < workers; ++i)
                workers_.emplace_back(&Fabric::service, this, i);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Fabric() { stop(); }
    Fabric(const Fabric &) = delete;
    Fabric &operator=(const Fabric &) = delete;

    // All return messages from all groups are drained before run returns (or
    // rethrows). The mutex/condition-variable fence makes tile writes visible.
    // Failed commands can leave partial writes, so callers publish their final
    // application output only after run returns successfully.
    template<class F> void run(F &&compute) {
        std::lock_guard<std::mutex> submission(submit_mutex_);
        const auto start = Clock::now();
        std::unique_lock<std::mutex> lock(mutex_);
        compute_ = [&compute](unsigned tile) { compute(tile); };
        working_ = {};
        working_.command_id = latest_.command_id + 1;
        working_.workers = static_cast<unsigned>(workers_.size());
        error_ = nullptr;
        for (auto &group : groups_) group.inbox_command = working_.command_id;
        next_group_ = 0;
        remaining_ = group_count;
        ready_.notify_all();
        retired_.wait(lock, [this] { return remaining_ == 0; });
        working_.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        // The end-of-command publication fence requires one successful
        // completion from each group. A drained failed command is observable
        // for diagnosis but cannot publish a successful dependent result.
        working_.success = !error_ && working_.published_groups == group_count;
        latest_ = working_;
        compute_ = nullptr;
        if (error_) std::rethrow_exception(error_);
        if (!latest_.success) throw std::logic_error("incomplete ThPU publication fence");
    }

    // Snapshot of the last *retired* command; stable on this calling thread
    // until its next last() call. Use a copy for longer-lived evidence.
    const Receipt &last() const {
        thread_local Receipt snapshot;
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot = latest_;
        return snapshot;
    }
};

} // namespace thpu180
