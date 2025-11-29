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

__device__ inline float cubic_weight(float x)
{
    x = fabsf(x);
    if (x <= 1.0f)
        return (1.5f*x - 2.5f)*x*x + 1.0f;
    else if (x < 2.0f)
        return ((-0.5f*x + 2.5f)*x - 4.0f)*x + 2.0f;
    else
        return 0.0f;
}

__device__ inline float sinc(float x)
{
    if (x == 0.0f) return 1.0f;
    x *= M_PI;
    return sinf(x) / x;
}

__device__ inline float lanczos_weight(float x, int a = 3) // Use Lanczos-3
{
    x = fabsf(x);
    if (x >= a) return 0.0f;
    return sinc(x) * sinc(x / a);
}

__device__ inline float sampleY_bilinear(
    const uint8_t* srcY, int pitchY,
    float sx, float sy,
    int w, int h)
{
    int x0 = floorf(sx), y0 = floorf(sy);
    int x1 = min(x0+1, w-1), y1 = min(y0+1, h-1);

    float fx = sx - x0;
    float fy = sy - y0;

    float p00 = srcY[y0*pitchY + x0];
    float p10 = srcY[y0*pitchY + x1];
    float p01 = srcY[y1*pitchY + x0];
    float p11 = srcY[y1*pitchY + x1];

    return (1-fx)*(1-fy)*p00 +
           fx*(1-fy)*p10 +
           (1-fx)*fy*p01 +
           fx*fy*p11;
}

__device__ inline float2 sampleUV_bilinear(
    const uint8_t* srcUV, int pitchUV,
    float sx, float sy,
    int w, int h)
{
    int x0 = floorf(sx), y0 = floorf(sy);
    int x1 = min(x0+1, w-1), y1 = min(y0+1, h-1);

    float fx = sx - x0;
    float fy = sy - y0;

    int idx00 = y0*pitchUV + 2*x0;
    int idx10 = y0*pitchUV + 2*x1;
    int idx01 = y1*pitchUV + 2*x0;
    int idx11 = y1*pitchUV + 2*x1;

    float2 out;
    out.x = (1-fx)*(1-fy)*srcUV[idx00+0] + fx*(1-fy)*srcUV[idx10+0] +
            (1-fx)*fy*srcUV[idx01+0] + fx*fy*srcUV[idx11+0];

    out.y = (1-fx)*(1-fy)*srcUV[idx00+1] + fx*(1-fy)*srcUV[idx10+1] +
            (1-fx)*fy*srcUV[idx01+1] + fx*fy*srcUV[idx11+1];

    return out;
}

__device__ inline float sampleY_bicubic(
    const uint8_t* srcY, int pitchY,
    float sx, float sy,
    int w, int h)
{
    int ix = floorf(sx);
    int iy = floorf(sy);

    float dx = sx - ix;
    float dy = sy - iy;

    float w_x[4], w_y[4];
    for (int i=0;i<4;i++){
        w_x[i] = cubic_weight((i - 1) - dx);
        w_y[i] = cubic_weight((i - 1) - dy);
    }

    float sum = 0.0f;

    for (int m = 0; m < 4; m++)
    for (int n = 0; n < 4; n++) {
        int sx_ = min(max(ix + n - 1, 0), w - 1);
        int sy_ = min(max(iy + m - 1, 0), h - 1);
        sum += srcY[sy_ * pitchY + sx_] * w_x[n] * w_y[m];
    }

    return sum;
}

__device__ inline float2 sampleUV_bicubic(
    const uint8_t* srcUV, int pitchUV,
    float sx, float sy,
    int w, int h)
{
    int ix = floorf(sx);
    int iy = floorf(sy);

    float dx = sx - ix;
    float dy = sy - iy;

    float w_x[4], w_y[4];
    for (int i=0;i<4;i++){
        w_x[i] = cubic_weight((i - 1) - dx);
        w_y[i] = cubic_weight((i - 1) - dy);
    }

    float sumU=0.0f, sumV=0.0f;

    for (int m = 0; m < 4; m++)
    for (int n = 0; n < 4; n++) {
        int sx_ = min(max(ix + n - 1, 0), w - 1);
        int sy_ = min(max(iy + m - 1, 0), h - 1);

        int idx = sy_ * pitchUV + sx_ * 2;

        float U = srcUV[idx+0];
        float V = srcUV[idx+1];
        float wt = w_x[n] * w_y[m];

        sumU += U * wt;
        sumV += V * wt;
    }

    return make_float2(sumU, sumV);
}

__device__ inline float sampleY_lanczos(
    const uint8_t* srcY, int pitchY,
    float sx, float sy,
    int w, int h)
{
    float gx = sx - 0.5f;
    float gy = sy - 0.5f;

    int ix = floorf(gx);
    int iy = floorf(gy);

    float sum=0.0f, norm=0.0f;

    for(int m=-3;m<=3;m++)
    for(int n=-3;n<=3;n++){
        int sx_ = min(max(ix+n, 0), w-1);
        int sy_ = min(max(iy+m, 0), h-1);

        float wx = lanczos_weight(gx - (ix+n));
        float wy = lanczos_weight(gy - (iy+m));
        float wgt = wx * wy;

        sum += srcY[sy_ * pitchY + sx_] * wgt;
        norm += wgt;
    }

    return sum / norm;
}

__device__ inline float2 sampleUV_lanczos(
    const uint8_t* srcUV, int pitchUV,
    float sx, float sy,
    int w, int h)
{
    float gx = sx - 0.5f;
    float gy = sy - 0.5f;

    int ix = floorf(gx);
    int iy = floorf(gy);

    float sumU=0.0f, sumV=0.0f, norm=0.0f;

    for(int m=-3;m<=3;m++)
    for(int n=-3;n<=3;n++){
        int sx_ = min(max(ix+n, 0), w-1);
        int sy_ = min(max(iy+m, 0), h-1);

        float wx = lanczos_weight(gx - (ix+n));
        float wy = lanczos_weight(gy - (iy+m));
        float wgt = wx * wy;

        int idx = sy_*pitchUV + sx_*2;

        sumU += srcUV[idx+0] * wgt;
        sumV += srcUV[idx+1] * wgt;
        norm += wgt;
    }

    return make_float2(sumU/norm, sumV/norm);
}

extern "C"
__global__ void fused_cscscale_kernel(
    const uint8_t *srcY,
    const uint8_t *srcUV,
    uint8_t *dstRGB,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int pitchY,
    int pitchUV,
    int pitchRGB,
    int interp_mode=0     // 0:bilinear(default), 1:bicubic, 2:lanczos
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    // Compute source coords
    float sx = (x + 0.5f) * src_w / dst_w;
    float sy = (y + 0.5f) * src_h / dst_h;

    float Y, U, V;

    // Y sampling
    if (interp_mode == 0) {
        // bilinear
        Y = sampleY_bilinear(srcY, pitchY, sx, sy, src_w, src_h);
    }
    else if (interp_mode == 1) {
        // bicubic
        Y = sampleY_bicubic(srcY, pitchY, sx, sy, src_w, src_h);
    }
    else {
        // lanczos
        Y = sampleY_lanczos(srcY, pitchY, sx, sy, src_w, src_h);
    }

    // UV sampling
    float sxc = sx * 0.5f;
    float syc = sy * 0.5f;
    float2 UV;

    if (interp_mode == 0) {
        UV = sampleUV_bilinear(srcUV, pitchUV, sxc, syc, src_w/2, src_h/2);
    }
    else if (interp_mode == 1) {
        UV = sampleUV_bicubic(srcUV, pitchUV, sxc, syc, src_w/2, src_h/2);
    }
    else {
        UV = sampleUV_lanczos(srcUV, pitchUV, sxc, syc, src_w/2, src_h/2);
    }

    U = UV.x;
    V = UV.y;

    // YUV2RGB
    float Yf = Y * (1.0f / 255.0f);
    float Uf = U * (1.0f / 255.0f);
    float Vf = V * (1.0f / 255.0f);

    float3 rgb = yuv_to_rgb_bt709(Yf, Uf, Vf);

    // clamp (avoid overflow)
    rgb.x = fminf(fmaxf(rgb.x, 0.0f), 1.0f);
    rgb.y = fminf(fmaxf(rgb.y, 0.0f), 1.0f);
    rgb.z = fminf(fmaxf(rgb.z, 0.0f), 1.0f);

    // Write RGB
    uint8_t *row = dstRGB + y * pitchRGB;
    row[x*4 + 0] = (uint8_t)(rgb.x * 255.0f);
    row[x*4 + 1] = (uint8_t)(rgb.y * 255.0f);
    row[x*4 + 2] = (uint8_t)(rgb.z * 255.0f);
    row[x*4 + 3] = 255;
    
    /* To debug: transfer it back to yuv */
    uint8_t *base = dstRGB + pitchRGB * dst_h;

    // Write Y
    uint8_t *dstY = base + y * dst_w;
    dstY[x] = (uint8_t)(Y);

    // Write UV (1 sample per 2x2 block)
    if ((x % 2 == 0) && (y % 2 == 0)) {
        uint8_t *dstUV = base + dst_h * dst_w + (y/2) * dst_w + x;
        dstUV[0] = (uint8_t)(U);
        dstUV[1] = (uint8_t)(V);
    }
}


// Lanczos kernel
extern "C"
__global__ void nv12_lanczos_kernel(
    const uint8_t *srcY,
    const uint8_t *srcUV,
    uint8_t *dstY,
    uint8_t *dstUV,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int src_pitchY,
    int src_pitchUV,
    int dst_pitchY,
    int dst_pitchUV
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    float gx = (x + 0.5f) * (float)src_w / dst_w - 0.5f;
    float gy = (y + 0.5f) * (float)src_h / dst_h - 0.5f;

    int ix = floorf(gx);
    int iy = floorf(gy);

    float sumY = 0.0f;
    float norm  = 0.0f;

    for (int m=-3;m<=3;m++)
    for (int n=-3;n<=3;n++){
        int sx = min(max(ix+n, 0), src_w-1);
        int sy = min(max(iy+m, 0), src_h-1);
        float w = lanczos_weight(gx - (ix+n)) * lanczos_weight(gy - (iy+m));
        sumY += srcY[sy*src_pitchY + sx] * w;
        norm += w;
    }

    dstY[y*dst_pitchY + x] = (uint8_t)(sumY / norm);

    // UV
    int uv_w = dst_w/2;
    int uv_h = dst_h/2;

    int ux = x/2;
    int uy = y/2;
    if (ux>=uv_w || uy>=uv_h) return;

    float gxUV = (ux + 0.5f) * ((float)src_w/2)/uv_w - 0.5f;
    float gyUV = (uy + 0.5f) * ((float)src_h/2)/uv_h - 0.5f;

    int ixUV = floorf(gxUV);
    int iyUV = floorf(gyUV);

    float sumU=0.0f, sumV=0.0f;
    float normUV=0.0f;

    for (int m=-3;m<=3;m++)
    for (int n=-3;n<=3;n++){
        int sx = min(max(ixUV+n, 0), (src_w/2)-1);
        int sy = min(max(iyUV+m, 0), (src_h/2)-1);

        int idx = sy*src_pitchUV + sx*2;

        float w = lanczos_weight(gxUV-(ixUV+n)) * lanczos_weight(gyUV-(iyUV+m));
        sumU += srcUV[idx+0] * w;
        sumV += srcUV[idx+1] * w;
        normUV += w;
    }

    int out_idx = uy*dst_pitchUV + ux*2;
    dstUV[out_idx+0] = (uint8_t)(sumU / normUV);
    dstUV[out_idx+1] = (uint8_t)(sumV / normUV);
}

// bicubic kernel
extern "C"
__global__ void nv12_bicubic_kernel(
    const uint8_t *srcY,
    const uint8_t *srcUV,
    uint8_t *dstY,
    uint8_t *dstUV,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int src_pitchY,
    int src_pitchUV,
    int dst_pitchY,
    int dst_pitchUV
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    float gx = (x + 0.5f) * (float)src_w / dst_w - 0.5f;
    float gy = (y + 0.5f) * (float)src_h / dst_h - 0.5f;

    int ix = floorf(gx);
    int iy = floorf(gy);

    float dx = gx - ix;
    float dy = gy - iy;

    float w_x[4], w_y[4];
    for (int i = 0; i < 4; i++) {
        w_x[i] = cubic_weight((i - 1) - dx);
        w_y[i] = cubic_weight((i - 1) - dy);
    }

    // Y plane
    float sumY = 0.0f;
    for (int m = 0; m < 4; m++)
    for (int n = 0; n < 4; n++) {
        int sx = min(max(ix + n - 1, 0), src_w - 1);
        int sy = min(max(iy + m - 1, 0), src_h - 1);
        sumY += srcY[sy * src_pitchY + sx] * w_x[n] * w_y[m];
    }
    dstY[y * dst_pitchY + x] = (uint8_t)max(0.0f, min(255.0f, sumY));

    // UV plane (1/2)
    int uv_w = dst_w / 2;
    int uv_h = dst_h / 2;

    int ux = x / 2;
    int uy = y / 2;
    if (ux >= uv_w || uy >= uv_h) return;

    float gxUV = (ux + 0.5f) * ((float)src_w/2) / uv_w - 0.5f;
    float gyUV = (uy + 0.5f) * ((float)src_h/2) / uv_h - 0.5f;

    int ixUV = floorf(gxUV);
    int iyUV = floorf(gyUV);

    float dxUV = gxUV - ixUV;
    float dyUV = gyUV - iyUV;

    float w_x_uv[4], w_y_uv[4];
    for (int i=0;i<4;i++){
        w_x_uv[i] = cubic_weight((i - 1) - dxUV);
        w_y_uv[i] = cubic_weight((i - 1) - dyUV);
    }

    float sumU = 0.0f, sumV = 0.0f;
    for (int m = 0; m < 4; m++)
    for (int n = 0; n < 4; n++) {
        int sx = min(max(ixUV + n - 1, 0), (src_w/2) - 1);
        int sy = min(max(iyUV + m - 1, 0), (src_h/2) - 1);

        int idx = sy * src_pitchUV + sx*2;
        float U = srcUV[idx + 0];
        float V = srcUV[idx + 1];

        float w = w_x_uv[n]*w_y_uv[m];
        sumU += U * w;
        sumV += V * w;
    }

    int out_idx = uy * dst_pitchUV + ux*2;
    dstUV[out_idx + 0] = (uint8_t)max(0.0f, min(255.0f, sumU));
    dstUV[out_idx + 1] = (uint8_t)max(0.0f, min(255.0f, sumV));
}

// NV12 scaling linear kernel
extern "C"
__global__ void nv12_linear_kernel(
    const uint8_t *srcY,
    const uint8_t *srcUV,
    uint8_t       *dstY,
    uint8_t       *dstUV,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int src_pitchY,
    int src_pitchUV,
    int dst_pitchY,
    int dst_pitchUV
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Y plane scaling
    if (x < dst_w && y < dst_h)
    {
        float sx = (x + 0.5f) * src_w / dst_w;
        float sy = (y + 0.5f) * src_h / dst_h;

        int x0 = floorf(sx);
        int y0 = floorf(sy);
        int x1 = min(x0+1, src_w-1);
        int y1 = min(y0+1, src_h-1);

        float fx = sx - x0;
        float fy = sy - y0;

        float p00 = srcY[y0 * src_pitchY + x0];
        float p10 = srcY[y0 * src_pitchY + x1];
        float p01 = srcY[y1 * src_pitchY + x0];
        float p11 = srcY[y1 * src_pitchY + x1];

        float outY = (1-fx)*(1-fy)*p00 + (fx) *(1-fy)*p10 + (1-fx)*(fy)*p01 + (fx) *(fy)*p11;

        dstY[y * dst_pitchY + x] = (uint8_t)(outY);
    }

    // UV plane scaling (1/2)
    int uv_w = dst_w / 2;
    int uv_h = dst_h / 2;

    int ux = x;
    int uy = y;

    if (ux < uv_w && uy < uv_h)
    {
        float sx = (ux + 0.5f) * (src_w/2) / uv_w;
        float sy = (uy + 0.5f) * (src_h/2) / uv_h;

        int x0 = floorf(sx);
        int y0 = floorf(sy);
        int x1 = min(x0+1, (src_w/2)-1);
        int y1 = min(y0+1, (src_h/2)-1);

        float fx = sx - x0;
        float fy = sy - y0;

        // UV are interleaved: [U,V,U,V,...]
        int idx00 = y0 * src_pitchUV + x0 * 2;
        int idx10 = y0 * src_pitchUV + x1 * 2;
        int idx01 = y1 * src_pitchUV + x0 * 2;
        int idx11 = y1 * src_pitchUV + x1 * 2;

        float U00 = srcUV[idx00 + 0];
        float V00 = srcUV[idx00 + 1];
        float U10 = srcUV[idx10 + 0];
        float V10 = srcUV[idx10 + 1];
        float U01 = srcUV[idx01 + 0];
        float V01 = srcUV[idx01 + 1];
        float U11 = srcUV[idx11 + 0];
        float V11 = srcUV[idx11 + 1];

        float outU = (1-fx)*(1-fy)*U00 + (fx) *(1-fy)*U10 + (1-fx)*(fy)*U01 + (fx) *(fy)*U11;

        float outV = (1-fx)*(1-fy)*V00 + (fx) *(1-fy)*V10 + (1-fx)*(fy)*V01 + (fx) *(fy)*V11;

        int out_idx = uy * dst_pitchUV + ux*2;
        dstUV[out_idx + 0] = (uint8_t)(outU);
        dstUV[out_idx + 1] = (uint8_t)(outV);
    }
}

// Single channel scaling kernel
extern "C"
__global__ void onech_scaleonly_kernel(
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

// Passthrough kernel (no CSC, no scaling)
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
