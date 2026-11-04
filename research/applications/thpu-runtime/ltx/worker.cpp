#include "stable-diffusion.h"
#include "thpu_ltx.h"
#include "json.hpp"
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <memory>
#include <regex>
#include <thread>
#include <sys/prctl.h>
#include <unistd.h>
using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;
namespace fs=std::filesystem;
static std::mutex output_mutex;
static std::string job_id;
static volatile std::sig_atomic_t cancel_requested=0;
static void emit(Json value){std::lock_guard<std::mutex> guard(output_mutex);std::cout<<value.dump()<<std::endl;}
static void progress(int step,int steps,float seconds,void*){emit({{"type","progress"},{"id",job_id},{"step",step},{"steps",steps},{"step_seconds",seconds}});}

int main(int argc,char **argv){
    if(argc!=3){std::cerr<<"Usage: thpu-ltx-worker model-directory result-directory\n";return 2;}
    prctl(PR_SET_PDEATHSIG,SIGTERM);if(getppid()==1)return 2;
    std::signal(SIGUSR1,[](int){cancel_requested=1;});
    sd_set_log_callback([](sd_log_level_t,const char *text,void*){std::fputs(text,stderr);std::fputc('\n',stderr);},nullptr);
    sd_set_progress_callback(progress,nullptr);
    fs::path model=argv[1],results=argv[2];fs::create_directories(results);
    auto path=[&](const char *name){return (model/name).string();};
    auto diffusion=path("ltx-2.3-22b-distilled-Q4_K_M.gguf");
    auto text=path("gemma-3-12b-it-qat-UD-Q4_K_XL.gguf");
    auto connector=path("ltx-2.3-22b-distilled_embeddings_connectors.safetensors");
    auto vae=path("ltx-2.3-22b-distilled_video_vae.safetensors");
    auto audio=path("ltx-2.3-22b-distilled_audio_vae.safetensors");
    sd_ctx_params_t params;sd_ctx_params_init(&params);
    params.diffusion_model_path=diffusion.c_str();params.llm_path=text.c_str();params.embeddings_connectors_path=connector.c_str();
    params.vae_path=vae.c_str();params.audio_vae_path=audio.c_str();params.n_threads=3;
    params.backend="cpu";params.params_backend="cpu";params.enable_mmap=true;params.eager_load=false;
    params.conditioning_cache_size=1;params.rng_type=CPU_RNG;params.sampler_rng_type=CPU_RNG;
    emit({{"type","loading"}});auto started=Clock::now();
    auto context=new_sd_ctx(&params);
    if(!context){emit({{"type","fatal"},{"error","LTX context creation failed; see worker log"}});return 1;}
    std::atomic<bool> closing{false};
    std::thread monitor([&]{while(!closing){if(cancel_requested){sd_cancel_generation(context,SD_CANCEL_ALL);cancel_requested=0;}std::this_thread::sleep_for(std::chrono::milliseconds(100));}});
    emit({{"type","ready"},{"pid",getpid()},{"tiles",thpu_ltx_compute_tiles()},{"workers",thpu_ltx_cpu_workers()},{"load_seconds",std::chrono::duration<double>(Clock::now()-started).count()}});
    std::string line;
    while(std::getline(std::cin,line)){
        try{
            auto request=Json::parse(line);job_id=request.at("id").get<std::string>();
            if(!std::regex_match(job_id,std::regex("[0-9a-f]{32}")))throw std::runtime_error("Invalid job ID");
            std::string prompt=request.at("prompt");int width=request.at("width"),height=request.at("height"),frames=request.at("frames");
            int64_t seed=request.at("seed");
            if(prompt.empty() || prompt.size()>4096 || prompt.find('\0')!=std::string::npos || width<128 || height<128 || width>768 || height>768 || width%64 || height%64 || frames<9 || frames>97 || (frames-1)%8)throw std::runtime_error("Invalid generation request");
            auto folder=results/job_id;fs::create_directories(folder);
            sd_cancel_generation(context,SD_CANCEL_RESET);thpu_ltx_begin((folder/"tiles.jsonl").c_str());
            sd_vid_gen_params_t generation;sd_vid_gen_params_init(&generation);
            generation.prompt=prompt.c_str();generation.negative_prompt="";generation.width=width;generation.height=height;
            generation.video_frames=frames;generation.fps=24;generation.seed=seed;
            generation.sample_params.sample_method=EULER_SAMPLE_METHOD;generation.sample_params.scheduler=LTX2_SCHEDULER;
            generation.sample_params.sample_steps=8;generation.sample_params.guidance.txt_cfg=1;
            float sigmas[]{1.f,.99375f,.9875f,.98125f,.975f,.909375f,.725f,.421875f,0.f};
            generation.sample_params.custom_sigmas=sigmas;generation.sample_params.custom_sigmas_count=9;
            generation.vae_tiling_params.enabled=true;generation.vae_tiling_params.temporal_tiling=true;
            generation.vae_tiling_params.tile_size_w=256;generation.vae_tiling_params.tile_size_h=256;
            emit({{"type","started"},{"id",job_id}});auto begin=Clock::now();sd_video_generation_result_t *result=nullptr;
            bool ok=generate_video(context,&generation,&result);
            std::unique_ptr<sd_video_generation_result_t,decltype(&free_sd_video_generation_result)> owned(result,free_sd_video_generation_result);
            if(!ok || !result)throw std::runtime_error("Generation cancelled or failed; see worker log");
            Json metadata={{"frames",result->frame_count},{"fps",result->fps},{"seconds",std::chrono::duration<double>(Clock::now()-begin).count()},{"thpu_calls",thpu_ltx_calls()}};
            if(!thpu_ltx_calls())throw std::runtime_error("No LTX projection was executed by ThPU");
            std::ofstream rgb(folder/"frames.rgb",std::ios::binary);
            for(int i=0;i<result->frame_count;++i){const auto &frame=result->frames[i];if(frame.width!=unsigned(width) || frame.height!=unsigned(height) || frame.channel!=3)throw std::runtime_error("Unexpected frame shape");rgb.write(reinterpret_cast<const char*>(frame.data),size_t(width)*height*3);}
            rgb.close();if(!rgb)throw std::runtime_error("Video frame write failed");
            metadata["width"]=width;metadata["height"]=height;metadata["tiles"]=Json::array();
            for(unsigned i=0;i<thpu_ltx_compute_tiles();++i)metadata["tiles"].push_back(thpu_ltx_qmuls(i));
            if(result->audio && result->audio->data && result->audio->sample_count){
                auto a=result->audio;std::ofstream sound(folder/"audio.f32",std::ios::binary);
                sound.write(reinterpret_cast<const char*>(a->data),a->sample_count*a->channels*sizeof(float));sound.close();
                if(!sound)throw std::runtime_error("Audio write failed");
                metadata["audio"]={{"sample_rate",a->sample_rate},{"channels",a->channels},{"samples",a->sample_count}};
            }
            if(result->generation_info)std::ofstream(folder/"generation.json")<<result->generation_info;
            owned.reset();std::ofstream(folder/"native-result.json")<<metadata.dump(2)<<'\n';
            metadata["type"]="done";metadata["id"]=job_id;emit(metadata);
        }catch(const std::exception &error){emit({{"type","error"},{"id",job_id},{"error",error.what()}});}
    }
    closing=true;monitor.join();free_sd_ctx(context);return 0;
}
