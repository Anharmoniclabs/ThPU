// Linux UIO map0 register transport. Only open an explicit /dev/uioN, then
// require all four read-only identification banks before allowing writes.
#ifndef THPU_FABRIC_UIO_H
#define THPU_FABRIC_UIO_H
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

class Uio {
    int fd_ = -1;
    void *map_ = MAP_FAILED;
    size_t length_ = 0;
    volatile uint32_t *regs_ = nullptr;
    static unsigned long attribute(const std::string &file) {
        std::ifstream stream(file);
        std::string raw;
        if (!(stream >> raw)) throw std::runtime_error("cannot read UIO map0 attributes");
        size_t end;
        const auto v = std::stoul(raw, &end, 0);
        if (end != raw.size()) throw std::runtime_error("invalid UIO map0 attribute");
        return v;
    }
    void close_all() {
        if (map_ != MAP_FAILED) munmap(map_, length_);
        if (fd_ >= 0) close(fd_);
    }
public:
    explicit Uio(const std::string &dev) {
        const std::string prefix = "/dev/uio";
        if (dev.compare(0,prefix.size(),prefix) || dev.size()==prefix.size() ||
            dev.find_first_not_of("0123456789",prefix.size())!=std::string::npos)
            throw std::runtime_error("expected exact /dev/uioN path");
        const std::string attrs="/sys/class/uio/"+dev.substr(5)+"/maps/map0/";
        const auto delta=attribute(attrs+"offset"), size=attribute(attrs+"size");
        const auto page=sysconf(_SC_PAGESIZE);
        if (page<=0 || delta>=static_cast<size_t>(page) || delta%4 || size<delta+256)
            throw std::runtime_error("UIO map0 lacks an aligned 256-byte register window");
        try {
            fd_=open(dev.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_SYNC);
            struct stat st{};
            if (fd_<0 || fstat(fd_,&st) || !S_ISCHR(st.st_mode) || flock(fd_,LOCK_EX|LOCK_NB))
                throw std::runtime_error("UIO character device unavailable or in use");
            length_=delta+256;
            map_=mmap(nullptr,length_,PROT_READ|PROT_WRITE,MAP_SHARED,fd_,0);
            if (map_==MAP_FAILED) throw std::runtime_error("UIO mmap failed");
            regs_=reinterpret_cast<volatile uint32_t*>(static_cast<char*>(map_)+delta);
            for (unsigned tile=0; tile<4; ++tile) {
                const unsigned base=tile*64;
                if (read(base,13)!=0x54485034 || read(base,14)!=1 || read(base,12)!=tile)
                    throw std::runtime_error("MMIO identity or register version mismatch");
                if (read(base,8)&8) throw std::runtime_error("ThPU tile is busy");
            }
        } catch (...) {close_all(); throw;}
    }
    ~Uio() {close_all();}
    uint32_t read(unsigned base, unsigned word) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        auto value=regs_[base/4+word];
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return value;
    }
    void write(unsigned base, unsigned word, uint32_t value) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        regs_[base/4+word]=value;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    uint64_t count(unsigned base) {
        uint32_t lo, hi;
        do {hi=read(base,11); lo=read(base,10);} while (hi!=read(base,11));
        return (uint64_t(hi)<<32)|lo;
    }
    bool settle(unsigned base,uint64_t expected) {
        const auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(100);
        do {
            if (count(base)==expected) return true;
        } while (std::chrono::steady_clock::now()<end);
        return false;
    }
};
#endif
