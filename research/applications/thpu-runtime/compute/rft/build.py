"""Build original and ThPU-routed canonical engines from a pinned source snapshot.

Linux/WSL: python3 build.py --out /home/.../.local/share/thpu-rft-v1/build
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
COMPUTE=HERE.parent
VENDOR=HERE/'vendor'

def replace(text, old, new):
    assert text.count(old)==1, old[:100]
    return text.replace(old,new)

def patch_engine(text, fuse=False):
    text=replace(text,'#include <fftw3.h>','#include <fftw3.h>\n#include "thpu_rft_adapter.hpp"')
    text=replace(text,'gram_fft_(2 * n)','gram_backend_(n)')
    text=replace(text,'    FftwWorkspace gram_fft_;','    thpu::compute::CanonicalGram gram_backend_;\n    std::vector<Complex> phases_positive_, phases_negative_;')
    text=replace(text,'        gram_spectrum_ = gram_fft_.spectrum(gram_embedding);','''        gram_backend_.prepare(gram_embedding);
        phases_positive_.resize(n_+1); phases_negative_.resize(n_+1);
        for (size_t i=0; i<=n_; ++i) {
            const double index=static_cast<double>(i);
            phases_positive_[i]=cis(PI * PHI * index * index);
            phases_negative_[i]=cis(-PI * PHI * index * index);
        }''')
    old='''        std::vector<Complex> padded(2 * n_, Complex(0.0));
        std::copy(vector.begin(), vector.end(), padded.begin());
        const auto convolution = gram_fft_.convolve(padded, gram_spectrum_);
        return ComplexVec(convolution.begin(), convolution.begin() + static_cast<std::ptrdiff_t>(n_));'''
    text=replace(text,old,'        return gram_backend_.apply(vector);')
    text=replace(text,'input[k] * cis(-PI * PHI * index * index)','input[k] * phases_negative_[k]')
    text=replace(text,'* cis(-PI * PHI * frequency * frequency) * inv_sqrt_n','* phases_negative_[k+1] * inv_sqrt_n')
    text=replace(text,'coeffs[k] * cis(PI * PHI * frequency * frequency)','coeffs[k] * phases_positive_[k+1]')
    text=replace(text,'* cis(PI * PHI * index * index) * inv_sqrt_n','* phases_positive_[sample] * inv_sqrt_n')
    if fuse:
        # Linearity of the existing rational sum: accumulate each weighted CG
        # increment directly, eliminating 64 solution vectors and their final
        # reduction. Same poles, weights, iteration cap and stopping tolerance.
        text=replace(text,'        std::vector<ComplexVec> solutions(count, ComplexVec(n_, Complex(0.0)));',
                     '        ComplexVec accumulated(n_, Complex(0.0));')
        text=replace(text,'                for (size_t i = 0; i < n_; ++i) {\n                    solutions[j][i] += alpha * ratio * shifted_directions[j][i];',
                     '                const double weighted_step=weights_[j] * (alpha * ratio);\n                for (size_t i = 0; i < n_; ++i) {\n                    accumulated[i] += weighted_step * shifted_directions[j][i];')
        text=replace(text,'''                ComplexVec output(n_, Complex(0.0));
                for (size_t j = 0; j < count; ++j)
                    for (size_t i = 0; i < n_; ++i) output[i] += weights_[j] * solutions[j][i];
                return output;''','                return accumulated;')
    return replace(text,'    ComplexVec gram_apply(const ComplexVec& vector) { return gram_matvec(vector); }',
                   '    ComplexVec gram_apply(const ComplexVec& vector) { return gram_matvec(vector); }\n    thpu_toeplitz_stats backend_stats() { return gram_backend_.stats(); }')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--measure-plans',action='store_true');args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    dependencies=out.parent/'dependencies/extracted/usr';include=dependencies/'include';nasm=dependencies/'bin/nasm'
    manifest=json.loads((VENDOR/'manifest.json').read_text())
    for name,digest in manifest['files'].items(): assert hashlib.sha256((VENDOR/name).read_bytes()).hexdigest()==digest,name
    commands=[]
    def run(command):
        commands.append(list(map(str,command)));subprocess.run(command,check=True)
    common=['g++','-std=c++17','-O3','-DNDEBUG','-mavx2','-mfma','-pthread','-DRFTMW_ENABLE_ASM=0','-DRFTMW_HAVE_FFTW3=1','-DTHPU_RFT_MEASURE_PLANS='+str(int(args.measure_plans)),'-I'+str(include)]
    run(common+['-fPIC','-shared',str(COMPUTE/'thpu_compute.cpp'),'-l:libfftw3.so.3','-o',str(out/'libthpu_compute.so')])
    run(common+[str(COMPUTE/'test_compute.cpp'),'-L'+str(out),'-Wl,-rpath,$ORIGIN','-lthpu_compute','-o',str(out/'test_compute')])
    objects=[]
    for name in ('rftmw_sgemv_f32','rftmw_spectral_dot'):
        obj=out/(name+'.o');run([str(nasm),'-f','elf64',str(VENDOR/(name+'.asm')),'-o',str(obj)]);objects.append(str(obj))
    original=(VENDOR/'rftmw_fast_canonical.hpp').read_text()
    for mode in ('original','thpu-gram','thpu'):
        dest=out/mode;dest.mkdir(exist_ok=True)
        for name in manifest['files']:
            if name.endswith(('.hpp','.cpp','.c')):shutil.copyfile(VENDOR/name,dest/name)
        if mode!='original': (dest/'rftmw_fast_canonical.hpp').write_text(patch_engine(original,fuse=mode=='thpu'))
        core=(dest/'rftmw_core.hpp').read_text()
        core=replace(core,'class RFTMWEngine {','inline size_t thpu_rft_fallbacks = 0;\nclass RFTMWEngine {')
        for name in ('input','coeffs'):
            core=replace(core,'        } catch (...) {\n            if ('+name+'.size()',
                         '        } catch (...) {\n            ++thpu_rft_fallbacks;\n            if ('+name+'.size()')
        (dest/'rftmw_core.hpp').write_text(core)
        # Same extra observation API in both builds, outside the transform loops.
        daemon=(dest/'rftmwd.cpp').read_text()
        extra='''        if (cmd == "THPU.STATS") {
            if (a.size()!=2) return err("usage: THPU.STATS n");
            const size_t n=std::stoul(a[1]);
            if (!n || n>1024) return err("invalid size");
'''
        if mode!='original':
            extra+='''            const auto s=rftmw::fast_canonical::plan_for(n)->backend_stats();
            std::ostringstream o; o << "{\\"ok\\":true,\\"backend\\":\\"thpu_cpu_toeplitz_fftw\\",\\"n\\":" << s.n
            << ",\\"preparations\\":" << s.spectrum_preparations << ",\\"gram_calls\\":" << s.apply_calls
            << ",\\"fft_executions\\":" << s.fft_executions << ",\\"real_spectrum\\":" << s.hermitian_real_spectrum
            << ",\\"fallbacks\\":" << rftmw::thpu_rft_fallbacks << "}";
            return o.str();
'''
        else:extra+='            return "{\\"ok\\":true,\\"backend\\":\\"original_fftw_canonical\\"}";\n'
        extra+='''        }
        if (cmd == "RFT.PREPARE") {
            if (a.size()!=2) return err("usage: RFT.PREPARE n");
            const size_t n=std::stoul(a[1]);
            if (!n || n>1024) return err("invalid size");
            const auto start=std::chrono::steady_clock::now();
            rftmw::fast_canonical::plan_for(n);
            const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            std::ostringstream o; o.precision(17); o << "{\\"ok\\":true,\\"setup_us\\":" << us << "}"; return o.str();
        }
'''
        daemon=replace(daemon,'        if (cmd == "PING") return "{\\"ok\\":true,\\"pong\\":true}";',extra+'        if (cmd == "PING") return "{\\"ok\\":true,\\"pong\\":true}";')
        daemon=replace(daemon,'    rftmw::RFTMWEngine engine;\n    auto X = engine.forward_fast_canonical(x);',
                       '    rftmw::RFTMWEngine engine;\n    const auto thpu_start=std::chrono::steady_clock::now();\n    auto X = engine.forward_fast_canonical(x);\n    const double thpu_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-thpu_start).count();')
        daemon=replace(daemon,'    o.precision(12);','    o.precision(17);')
        daemon=replace(daemon,'    o << "{\\"ok\\":true,\\"coeffs\\":[";',
                       '    o << "{\\"ok\\":true,\\"engine_us\\":" << thpu_us << ",\\"fallbacks\\":" << rftmw::thpu_rft_fallbacks << ",\\"coeffs\\":[";')
        (dest/'rftmwd.cpp').write_text(daemon)
        flags=common+['-I'+str(dest),'-I'+str(HERE),'-I'+str(COMPUTE)]
        link=['-l:libfftw3.so.3']+(['-L'+str(out),'-Wl,-rpath,$ORIGIN/..','-lthpu_compute'] if mode!='original' else [])
        for target in ('rftmwd','test_fast_canonical'):
            run(flags+[str(dest/(target+'.cpp')),*objects,*link,'-Wl,-z,noexecstack','-o',str(dest/target)])
    (out/'build.json').write_text(json.dumps({'upstream':manifest['commit'],'commands':commands,
        'files':{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'libthpu_compute.so',out/'original/rftmwd',out/'thpu/rftmwd']}},indent=2)+'\n')

if __name__=='__main__':main()
