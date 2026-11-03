# One Colab Python cell. Reuses the tile built by the earlier ThPU cells.
from pathlib import Path
import hashlib, json, os, platform, shutil, statistics, subprocess, tempfile, time
import numpy as np

root = Path("/content")
tiles = [p for pattern in ("anharmonic_live35/tile_build/*/hardware/topogpu/build/native/*/libtgpu_host.so",
                           "thpu_matched_*/src/hardware/topogpu/build/native/*/libtgpu_host.so")
         for p in sorted(root.glob(pattern)) if (p.parents[3]/"host/native/tgpu_host.h").is_file()]
if not tiles:
    raise FileNotFoundError("Use the Colab runtime that completed the ThPU tile tests.")
lib = tiles[0]
out = Path(tempfile.mkdtemp(prefix="thpu_image_app_", dir=root))
cpu = str(min(os.sched_getaffinity(0)))
print("Run directory:", out, "| pinned CPU:", cpu, flush=True)

# Reproducible 2048 x 2048 grayscale inspection image: gradients, edges and noise.
n = 2048
y, x = np.ogrid[:n, :n]
rng = np.random.default_rng(1709)
img = ((x//8 + y//16 + 83*((x//64+y//80)%2) + rng.integers(0, 32, (n,n))) % 256).astype("uint8")
image = out/"input.pgm"
image.write_bytes(f"P5\n{n} {n}\n255\n".encode() + img.tobytes())
del img

src = out/"edge.cpp"
src.write_text(r'''
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef TILE
#include "tgpu_host.h"
#endif
int term(int d, int w) {
    int64_t p=int64_t(d)*w, q=(std::abs(p)+16384)/32768;
    return int(p<0 ? -q : q);
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    std::ifstream in(argv[1],std::ios::binary);
    std::ofstream out(argv[2],std::ios::binary);
    std::string magic; int w,h,maxv;
    if(!(in>>magic>>w>>h>>maxv) || magic!="P5" || maxv!=255 || w<1 || w>1000000 || h<1 || in.get()!='\n') return 2;
    out<<"P5\n"<<w<<" "<<h<<"\n65535\n";
    std::vector<uint8_t> prev(w),cur(w),next(w),encoded(2*w);
    auto readrow=[&](auto& row){return bool(in.read((char*)row.data(),w));};
    if(!readrow(cur)) return 3;
    prev=cur;
#ifdef TILE
    if(std::string(tgpu_abi_version())!="anharmoniclabs.tgpu.host.1") return 4;
    void* tile=tgpu_create(); if(!tile || tgpu_reset(tile)) return 5;
    std::vector<tgpu_wire_inputs> cmd(w); std::vector<tgpu_wire_outputs> ans(w);
    for(auto& a:cmd) { a.instruction=0x12u<<26; a.valid=1;
        a.wn=-32768; a.ws=24576; a.we=32767; a.ww=-16384; }
#endif
    for(int y=0;y<h;y++) {
        if(y+1<h) { if(!readrow(next)) return 6; } else next=cur;
        auto pack=[&](int x,int v){ unsigned u=unsigned(v+32768);
            encoded[2*x]=uint8_t(u>>8); encoded[2*x+1]=uint8_t(u); };
        for(int x=0;x<w;x++) {
            int c=cur[x]*256-32768, n=prev[x]*256-32768, s=next[x]*256-32768;
            int e=cur[std::min(w-1,x+1)]*256-32768, a=cur[std::max(0,x-1)]*256-32768;
#ifdef TILE
            cmd[x].a=c; cmd[x].north=n; cmd[x].south=s; cmd[x].east=e; cmd[x].west=a;
#else
            pack(x,std::clamp(term(c-n,-32768)+term(c-s,24576)+term(c-e,32767)+term(c-a,-16384),-32768,32767));
#endif
        }
#ifdef TILE
        if(tgpu_step_batch(tile,cmd.data(),ans.data(),w)) return 7;
        for(int x=0;x<w;x++) {
            if(!ans[x].out_valid || ans[x].illegal || ans[x].cycle!=uint64_t(y)*w+x+1) return 8;
            pack(x,ans[x].result);
        }
#endif
        out.write((const char*)encoded.data(),encoded.size());
        prev.swap(cur); cur.swap(next);
    }
#ifdef TILE
    tgpu_destroy(tile);
#endif
    out.close(); if(!out) return 9;
    std::ifstream status("/proc/self/status"); std::string line;
    while(std::getline(status,line)) if(line.rfind("VmHWM:",0)==0) {
        std::cout<<line<<'\n'; return 0;
    }
    return 10;
}
''')
flags = ["g++","-O3","-march=native","-std=c++17",str(src)]
for mode in ("CPU","ThPU"):
    extra = [] if mode=="CPU" else ["-DTILE","-I"+str(lib.parents[3]/"host/native"),
                                    str(lib),"-Wl,-rpath,"+str(lib.parent)]
    subprocess.run(flags+extra+["-o",str(out/mode)],check=True)

def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def once(mode):
    dest = out/(mode+".pgm")
    start = time.perf_counter_ns()
    proc = subprocess.run(["taskset","-c",cpu,str(out/mode),str(image),str(dest)],
                          capture_output=True,text=True,check=True)
    ms = (time.perf_counter_ns()-start)/1e6
    assert dest.stat().st_size == len(f"P5\n{n} {n}\n65535\n".encode()) + 2*n*n
    return dict(ms=ms, peak_KiB=int(proc.stdout.split()[1]), sha256=digest(dest))

ref = once("CPU")["sha256"]
assert once("ThPU")["sha256"] == ref, "Warm-up images differ"
rows = []
for trial in range(8):
    row = {m:once(m) for m in (("CPU","ThPU") if trial%2==0 else ("ThPU","CPU"))}
    assert all(r["sha256"]==ref for r in row.values()), "Output mismatch"
    rows.append(row)
    print(f"Pair {trial+1}/8 | CPU {row['CPU']['ms']:.1f} ms | ThPU {row['ThPU']['ms']:.1f} ms",flush=True)

report = dict(pixels=n*n, exact=True, input_sha256=digest(image), output_sha256=ref,
              tile_sha256=digest(lib), cpu=cpu, host=platform.platform(), trials=rows)
(out/"measurements.json").write_text(json.dumps(report,indent=2))
for field,label in (("ms","wall time (ms)"),("peak_KiB","peak RSS (KiB)")):
    a,b=[statistics.median(r[m][field] for r in rows) for m in ("CPU","ThPU")]
    wins=sum(r["ThPU"][field]<r["CPU"][field] for r in rows)
    print(f"{label}: CPU {a:.2f} | ThPU {b:.2f} | ThPU lower in {wins}/8 pairs")
print(f"Quality: all {n*n:,} output pixels matched in every trial.")
bundle=shutil.make_archive(str(out)+"_evidence","zip",out)
print("Evidence:",bundle)
from google.colab import files
files.download(bundle)
