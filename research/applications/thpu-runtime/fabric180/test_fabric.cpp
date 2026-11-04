#include "fabric180.hpp"
#include <array>
#include <atomic>
#include <iostream>

static void check(bool value) {
    if (!value) throw std::runtime_error("ThPU fabric test failed");
}

int main() {
    static_assert(thpu180::endpoints == 180);
    for (unsigned workers : {1u, 3u, 18u}) {
        thpu180::Fabric fabric(workers);
        std::array<std::atomic<unsigned>, thpu180::compute_tiles> calls{};
        auto count = [&](unsigned tile) { ++calls.at(tile); };
        fabric.run(count);
        auto good = fabric.last();
        check(good.success && good.command_id == 1 && good.workers == workers && good.published_groups == 18);
        for (unsigned g = 0; g < thpu180::group_count; ++g) {
            auto &r = good.groups[g];
            check(r.dispatch_id == 144 + 2*g && r.completion_id == 145 + 2*g);
            check(r.dispatched == 8 && r.completed == 8 && r.published == 1 && r.completion_mask == 255);
        }
        bool caught = false;
        try {
            fabric.run([&](unsigned tile) {
                count(tile);
                if (tile == 143) throw std::domain_error("injected failure");
            });
        } catch (const std::domain_error &) { caught = true; }
        auto failed = fabric.last();
        check(caught && !failed.success && failed.command_id == 2 && failed.published_groups == 17);
        check(failed.groups[17].completed == 7 && failed.groups[17].completion_mask == 127 &&
              failed.groups[17].published == 0);
        // Back-to-back submitting clients must each dispatch every owner once.
        std::thread a([&] { fabric.run(count); });
        std::thread b([&] { fabric.run(count); });
        a.join();
        b.join();
        check(fabric.last().success && fabric.last().command_id == 4);
        for (const auto &c : calls) check(c == 4);
    }
    std::cout << "PASS: 144 owners, 36 controllers, ownership masks, fault, concurrent submits and recovery\n";
}
