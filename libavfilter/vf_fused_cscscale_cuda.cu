// libavfilter/vf_fused_cscscale_cuda.cu
//
// Skeleton CUDA kernel for fused CSC + scale.
// Currently unused: it only demonstrates how to build PTX and link it.

extern "C"
__global__ void fused_cscscale_passthrough_kernel(
    const unsigned char *src,
    unsigned char       *dst,
    int                  width,
    int                  height,
    int                  src_pitch,
    int                  dst_pitch)
{
    // Simple 2D thread index (no bounds checking yet, skeleton only)
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int src_idx = y * src_pitch + x;
    int dst_idx = y * dst_pitch + x;

    // Skeleton: copy one byte (e.g. pretending it's a single-plane 8-bit image)
    dst[dst_idx] = src[src_idx];

    // NOTE:
    // In the real fused kernel you will:
    //   - interpret src as NV12/P010/etc (Y + interleaved UV),
    //   - do color space conversion to RGB/YUV target format,
    //   - optionally scale (use different src sampling positions),
    //   - write into dst with correct layout and pitch.
}
