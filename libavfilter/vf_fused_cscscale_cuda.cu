// libavfilter/vf_fused_cscscale_cuda.cu
//
// Skeleton CUDA kernel for fused CSC + scale.

extern "C" {
#include <stdint.h>
#include <cuda_runtime.h>
}

typedef unsigned char  uchar;
typedef unsigned short ushort;

// Bit-depth conversion
static const __device__ ushort mask_10bit = 0xFFC0;
static const __device__ ushort mask_16bit = 0xFFFF;

__device__ inline ushort conv_8to16(uchar v, ushort mask) {
    return ((ushort)v | ((ushort)v << 8)) & mask;
}
__device__ inline uchar conv_16to8(ushort v) { return v >> 8; }

// Interpolation helpers
template<typename T>
__device__ inline T texNearest(cudaTextureObject_t tex, float x, float y) {
    return tex2D<T>(tex, x, y);
}

// Basic bilinear sampling
template<typename T>
__device__ inline T texBilinear(cudaTextureObject_t tex, float x, float y) {
    int xi = floorf(x);
    int yi = floorf(y);

    float fx = x - xi;
    float fy = y - yi;

    T c00 = tex2D<T>(tex, xi,     yi);
    T c01 = tex2D<T>(tex, xi,     yi+1);
    T c10 = tex2D<T>(tex, xi+1,   yi);
    T c11 = tex2D<T>(tex, xi+1,   yi+1);

    return (T)(
        (1-fx)*(1-fy)*c00 +
        ( fx)*(1-fy)*c10 +
        (1-fx)*( fy)*c01 +
        ( fx)*( fy)*c11
    );
}

// Unified YUV420/NV12 sampling
// Fetch Y from full-res plane
__device__ inline float loadY(cudaTextureObject_t texY, float sx, float sy) {
    return texBilinear<float>(texY, sx, sy);
}

// Fetch U/V from half-res chroma plane
__device__ inline float2 loadUV(cudaTextureObject_t texUV,
                                float sx, float sy,
                                int chroma_w, int chroma_h)
{
    float2 uv;
    float u = texBilinear<float>(texUV, sx, sy);
    float v = texBilinear<float>(texUV, sx + chroma_w, sy); // if packed
    uv.x = u;
    uv.y = v;
    return uv;
}

// YUV2RGB matrix
__device__ inline float3 yuv_to_rgb_bt709(float Y, float U, float V)
{
    // Y, U, V assumed normalized
    float3 out;

    // BT.709 standard matrix:
    out.x = 1.164f * (Y - 0.0625f) + 1.793f * (V - 0.5f);
    out.y = 1.164f * (Y - 0.0625f) - 0.213f * (U - 0.5f) - 0.533f * (V - 0.5f);
    out.z = 1.164f * (Y - 0.0625f) + 2.112f * (U - 0.5f);

    return out;
}

extern "C"
__global__ void fused_cscscale_kernel(
    cudaTextureObject_t texY,
    cudaTextureObject_t texUV,
    uint8_t *dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int dst_pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    // Compute scaling position
    float sx = (x + 0.5f) * (float)src_w / dst_w;
    float sy = (y + 0.5f) * (float)src_h / dst_h;

    // Load Y + UV
    float Y = loadY(texY, sx, sy);
    float2 UV = loadUV(texUV, sx * 0.5f, sy * 0.5f, src_w * 0.5f, src_h * 0.5f);

    // Convert to RGB
    float3 rgb = yuv_to_rgb_bt709(Y, UV.x, UV.y);

    // Clamp
    rgb.x = fminf(fmaxf(rgb.x, 0.0f), 1.0f);
    rgb.y = fminf(fmaxf(rgb.y, 0.0f), 1.0f);
    rgb.z = fminf(fmaxf(rgb.z, 0.0f), 1.0f);

    // Store output (RGB24)
    uint8_t *row = dst + y * dst_pitch;
    row[x*3 + 0] = (uint8_t)(rgb.x * 255.0f);
    row[x*3 + 1] = (uint8_t)(rgb.y * 255.0f);
    row[x*3 + 2] = (uint8_t)(rgb.z * 255.0f);
}

extern "C"
__global__ void fused_scaleonly_kernel(
    const unsigned char *src,
    unsigned char       *dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int src_pitch,
    int dst_pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dst_w || y >= dst_h)
        return;

    // input coordinates
    float sx = (x + 0.5f) * src_w / dst_w;
    float sy = (y + 0.5f) * src_h / dst_h;

    int x0 = floorf(sx);
    int y0 = floorf(sy);
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);

    float fx = sx - x0;
    float fy = sy - y0;

    float p00 = src[y0 * src_pitch + x0];
    float p10 = src[y0 * src_pitch + x1];
    float p01 = src[y1 * src_pitch + x0];
    float p11 = src[y1 * src_pitch + x1];

    float out = (1-fx)*(1-fy)*p00 +(fx)*(1-fy)*p10 +(1-fx)*(fy)*p01 + (fx)*(fy)*p11;

    dst[y * dst_pitch + x] = (unsigned char)out;
}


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
