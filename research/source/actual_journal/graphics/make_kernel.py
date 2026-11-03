"""Generate the exact signed source accepted by this fixed-grid specialization."""
from pathlib import Path
import numpy as np

n=64
freq=4*np.sin(np.pi*np.arange(n)/n)**2
kernel=np.fft.ifft2(.5/(.5+freq[:,None]+freq[None,:])).real.astype(np.float32)
table=",\n".join(", ".join(f"{float(x):.9e}f" for x in row) for row in kernel)
prefix="""// Fixed 64x64 periodic Green response for mu=0.5. CL_R / CL_UNORM_INT8.
__constant float impulse[4096] = {
"""
body="""
};
__kernel void thpu_green(write_only image2d_t dst, uint frame_index, read_only image2d_t src) {
    const int2 p=(int2)(get_global_id(0),get_global_id(1));
    const sampler_t sam=CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
    if (p.x >= 64 || p.y >= 64) return;
    float total=0.0f;
    for (int y=0;y<64;++y) for (int x=0;x<64;++x) {
        const int dx=(p.x-x+64)%64, dy=(p.y-y+64)%64;
        total+=impulse[64*dy+dx]*read_imagef(src,sam,(int2)(x,y)).x;
    }
    write_imagef(dst,p,(float4)(total,0.0f,0.0f,1.0f));
}
"""
Path(__file__).with_name("green.cl").write_text(prefix+table+body)
