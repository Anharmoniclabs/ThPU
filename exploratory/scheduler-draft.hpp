#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <cassert>

namespace egs {

class Scheduler;
class Task;

using TaskFn  = std::function<void()>;
using TaskPtr = std::shared_ptr<Task>;

// ---------------------------------------------------------------------------
// Completion barrier used by wait()
// ---------------------------------------------------------------------------
struct CompletionBarrier {
    explicit CompletionBarrier(int n)
        : remaining(n) {}

    void arrive() {
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard lock(mu);
            cv.notify_all();
        }
    }

    void wait() {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] {
            return remaining.load(std::memory_order_acquire) == 0;
        });
    }

    std::atomic<int>          remaining;
    std::mutex                mu;
    std::condition_variable   cv;
};

// ---------------------------------------------------------------------------
// Task
// ---------------------------------------------------------------------------
class Task : public std::enable_shared_from_this<Task> {
public:
    enum class State : int {
        Pending   = 0,   // not yet ready
        Ready     = 1,   // predecessors satisfied, waiting to run
        Running   = 2,
        Completed = 3,
        Failed    = 4
    };

    explicit Task(TaskFn fn)
        : fn_(std::move(fn))
        , pred_(0)
        , state_(State::Pending)
    {}

    // Must be called before any task in the graph is submitted.
    void precede(const TaskPtr& succ) {
        assert(succ);
        assert(state_.load(std::memory_order_relaxed) == State::Pending);
        assert(succ->state_.load(std::memory_order_relaxed) == State::Pending);
        successors_.push_back(succ);
        succ->pred_.fetch_add(1, std::memory_order_relaxed);
    }

    friend void precede(const TaskPtr& a, const TaskPtr& b) {
        a->precede(b);
    }

    State state() const {
        return state_.load(std::memory_order_acquire);
    }

    bool is_completed() const {
        auto s = state();
        return s == State::Completed || s == State::Failed;
    }

    std::exception_ptr exception() const {
        std::lock_guard lock(ex_mu_);
        return eptr_;
    }

private:
    friend class Scheduler;

    void run(Scheduler& sched);

    // Called under the task's completion path. Returns one continuation
    // (or nullptr). All other newly-ready successors are enqueued.
    TaskPtr notify_successors(Scheduler& sched);

    // Register a one-shot notification that will be called exactly once
    // when this task reaches Completed or Failed. Thread-safe.
    // Returns true if the notification was registered (task not yet done),
    // false if the task was already done (caller must handle immediately).
    bool try_register_completion(std::function<void()> cb);

    TaskFn                          fn_;
    std::atomic<int>                pred_;
    std::atomic<State>              state_;
    std::vector<TaskPtr>            successors_;          // immutable after submit

    // Completion notifications
    std::mutex                      notify_mu_;
    std::vector<std::function<void()>> completion_cbs_;
    bool                            completed_notified_ = false;

    // Exception
    mutable std::mutex              ex_mu_;
    std::exception_ptr              eptr_;
};

// ---------------------------------------------------------------------------
// Worker context (one per OS thread that belongs to the pool)
// ---------------------------------------------------------------------------
struct WorkerContext {
    Scheduler* sched  = nullptr;
    unsigned   index  = 0;
};

// ---------------------------------------------------------------------------
// Work-stealing deque
// ---------------------------------------------------------------------------
class WorkStealingDeque {
public:
    void push_bottom(TaskPtr t) {
        std::lock_guard lock(mu_);
        q_.push_back(std::move(t));
    }

    std::optional<TaskPtr> pop_bottom() {
        std::lock_guard lock(mu_);
        if (q_.empty()) return std::nullopt;
        TaskPtr t = std::move(q_.back());
        q_.pop_back();
        return t;
    }

    std::optional<TaskPtr> steal() {
        std::lock_guard lock(mu_);
        if (q_.empty()) return std::nullopt;
        TaskPtr t = std::move(q_.front());
        q_.pop_front();
        return t;
    }

    bool empty() const {
        std::lock_guard lock(mu_);
        return q_.empty();
    }

private:
    mutable std::mutex  mu_;
    std::deque<TaskPtr> q_;
};

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------
class Scheduler {
public:
    explicit Scheduler(unsigned num_threads = 0)
        : stop_(false)
        , outstanding_(0)
    {
        if (num_threads == 0)
            num_threads = std::max(1u, std::thread::hardware_concurrency());

        // 1. Fully construct all deques first (no concurrent access yet)
        deques_.reserve(num_threads);
        for (unsigned i = 0; i < num_threads; ++i)
            deques_.emplace_back(std::make_unique<WorkStealingDeque>());

        // 2. Only then start workers
        workers_.reserve(num_threads);
        for (unsigned i = 0; i < num_threads; ++i)
            workers_.emplace_back([this, i] { worker_loop(i); });
    }

    ~Scheduler() {
        {
            std::lock_guard lock(submit_mu_);
            stop_ = true;
        }
        submit_cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
    }

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    TaskPtr emplace(TaskFn fn) {
        return std::make_shared<Task>(std::move(fn));
    }

    // Roots must have pred == 0 and must not have been submitted before.
    void submit(const std::vector<TaskPtr>& roots) {
        for (const auto& r : roots) {
            if (!r) throw std::invalid_argument("null task");
            if (r->remaining_predecessors() != 0)
                throw std::logic_error("submit only accepts ready roots");
            // Transition Pending → Ready and enqueue
            State expected = Task::State::Pending;
            if (!r->state_.compare_exchange_strong(
                    expected, Task::State::Ready,
                    std::memory_order_acq_rel)) {
                throw std::logic_error("task already submitted or running");
            }
            outstanding_.fetch_add(1, std::memory_order_relaxed);
            enqueue(r);
        }
    }

    void submit(const TaskPtr& root) {
        submit(std::vector<TaskPtr>{root});
    }

    // Wait until every listed task has reached Completed or Failed.
    // Does NOT mutate the task graph. Safe to call after the tasks have
    // already finished.
    void wait(const std::vector<TaskPtr>& tasks) {
        if (tasks.empty()) return;

        auto barrier = std::make_shared<CompletionBarrier>(
            static_cast<int>(tasks.size()));

        for (const auto& t : tasks) {
            if (!t) throw std::invalid_argument("null task in wait");

            bool registered = t->try_register_completion([barrier] {
                barrier->arrive();
            });

            if (!registered) {
                // Already completed (or failed) – count it immediately
                barrier->arrive();
            }
        }

        barrier->wait();

        // Propagate the first exception, if any
        for (const auto& t : tasks) {
            if (auto e = t->exception())
                std::rethrow_exception(e);
        }
    }

    void wait(const TaskPtr& t) {
        wait(std::vector<TaskPtr>{t});
    }

    unsigned num_workers() const {
        return static_cast<unsigned>(workers_.size());
    }

private:
    friend class Task;

    // Thread-local worker identity (set once per worker thread)
    static thread_local WorkerContext tls_ctx;

    void enqueue(TaskPtr t) {
        if (tls_ctx.sched == this) {
            // Fast path: local deque
            deques_[tls_ctx.index]->push_bottom(std::move(t));
            return;
        }

        // Slow path: shared submission queue
        {
            std::lock_guard lock(submit_mu_);
            submit_q_.push_back(std::move(t));
        }
        submit_cv_.notify_one();
    }

    void worker_loop(unsigned id) {
        // Establish identity for this OS thread
        tls_ctx.sched = this;
        tls_ctx.index = id;

        std::mt19937 rng(std::random_device{}() + id);
        std::uniform_int_distribution<unsigned> dist(
            0, static_cast<unsigned>(deques_.size() - 1));

        while (true) {
            TaskPtr task;

            // 1. Own deque
            if (auto opt = deques_[id]->pop_bottom()) {
                task = std::move(*opt);
            }
            // 2. Shared queue
            else if (auto opt = try_pop_submit()) {
                task = std::move(*opt);
            }
            // 3. Steal
            else {
                for (int attempt = 0; attempt < 8; ++attempt) {
                    unsigned victim = dist(rng);
                    if (victim == id) continue;
                    if (auto opt = deques_[victim]->steal()) {
                        task = std::move(*opt);
                        break;
                    }
                }
            }

            if (!task) {
                std::unique_lock lock(submit_mu_);
                if (stop_ && submit_q_.empty() &&
                    outstanding_.load(std::memory_order_acquire) == 0) {
                    return;
                }
                submit_cv_.wait_for(lock, std::chrono::milliseconds(1),
                    [this] {
                        return stop_ || !submit_q_.empty() ||
                               outstanding_.load(std::memory_order_relaxed) == 0;
                    });
                continue;
            }

            // Execute (may throw)
            task->run(*this);

            // Drain continuations on this worker
            TaskPtr cont = task->notify_successors(*this);
            while (cont) {
                cont->run(*this);
                cont = cont->notify_successors(*this);
            }
        }
    }

    std::optional<TaskPtr> try_pop_submit() {
        std::lock_guard lock(submit_mu_);
        if (submit_q_.empty()) return std::nullopt;
        TaskPtr t = std::move(submit_q_.front());
        submit_q_.pop_front();
        return t;
    }

    std::vector<std::thread>                        workers_;
    std::vector<std::unique_ptr<WorkStealingDeque>> deques_;

    std::mutex                  submit_mu_;
    std::condition_variable     submit_cv_;
    std::deque<TaskPtr>         submit_q_;
    bool                        stop_;

    std::atomic<int>            outstanding_;   // tasks that have been submitted but not yet completed
};

// Definition of the thread-local context
inline thread_local WorkerContext Scheduler::tls_ctx{};

// ---------------------------------------------------------------------------
// Task implementation
// ---------------------------------------------------------------------------
inline void Task::run(Scheduler& sched) {
    State expected = State::Ready;
    if (!state_.compare_exchange_strong(expected, State::Running,
                                        std::memory_order_acq_rel)) {
        // Should never happen for a correctly constructed graph
        return;
    }

    try {
        if (fn_) fn_();
        state_.store(State::Completed, std::memory_order_release);
    } catch (...) {
        {
            std::lock_guard lock(ex_mu_);
            eptr_ = std::current_exception();
        }
        state_.store(State::Failed, std::memory_order_release);
    }

    // Notify anyone waiting on this specific task
    {
        std::lock_guard lock(notify_mu_);
        completed_notified_ = true;
        for (auto& cb : completion_cbs_)
            cb();
        completion_cbs_.clear();
    }

    sched.outstanding_.fetch_sub(1, std::memory_order_acq_rel);
}

inline TaskPtr Task::notify_successors(Scheduler& sched) {
    TaskPtr cont;
    for (auto& s : successors_) {
        if (s->pred_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // This successor is now ready
            State expected = State::Pending;
            if (s->state_.compare_exchange_strong(
                    expected, State::Ready, std::memory_order_acq_rel)) {
                sched.outstanding_.fetch_add(1, std::memory_order_relaxed);
                if (!cont) {
                    cont = s;                     // keep one continuation
                } else {
                    sched.enqueue(s);
                }
            }
        }
    }
    return cont;
}

inline bool Task::try_register_completion(std::function<void()> cb) {
    std::lock_guard lock(notify_mu_);
    if (completed_notified_) {
        return false;   // already finished – caller must arrive() immediately
    }
    completion_cbs_.push_back(std::move(cb));
    return true;
}

// Helper so that remaining_predecessors() is available
inline int Task::remaining_predecessors() const {
    return pred_.load(std::memory_order_acquire);
}

} // namespace egs