/*
 * Fused color space conversion + scaling CUDA filter (skeleton)
 *
 * Current version is a pass-through CUDA filter:
 * it accepts CUDA frames and forwards them unchanged.
 * This is only for bring-up and build / registration testing.
 *
 * What we have done so far:
 *   - added a CUDA kernel for only scaling
 * Later we will:
 *   - add a CUDA kernel (in .cu) for fused CSC + scaling,
 *   - call that kernel from filter_frame().
 */

#include <limits.h>

#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/cuda_check.h"
#include "libavutil/buffer.h"
#include "cuda/load_helper.h"

#include "avfilter.h"
#include "filters.h"
#include "video.h"

typedef struct FusedCSCScaleCUDAContext {
    const AVClass *class;

    // CUDA / HW context
    AVCUDADeviceContext *hwctx;
    CUmodule             cu_module;
    CUfunction           cu_func;
    CUstream             cu_stream;

    // For future use: logical output size, sw format, etc.
    int out_w;
    int out_h;
    enum AVPixelFormat sw_format;

    // HW frames context we allocate from (currently just reuses input's)
    AVBufferRef *frames_ctx;
} FusedCSCScaleCUDAContext;

#define OFFSET(x) offsetof(FusedCSCScaleCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption fused_cscscale_cuda_options[] = {
    { "out_w", "Output video width (unused in skeleton)",
      OFFSET(out_w), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "out_h", "Output video height (unused in skeleton)",
      OFFSET(out_h), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "format", "Output SW pixel format (unused in skeleton)",
      OFFSET(sw_format), AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NONE },
      INT_MIN, INT_MAX, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(fused_cscscale_cuda);

#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

/* PTX blob for this filter */
extern const unsigned char ff_vf_fused_cscscale_cuda_ptx_data[];
extern const unsigned int  ff_vf_fused_cscscale_cuda_ptx_len;

/* Load PTX and resolve the kernel symbol. */
static av_cold int fused_cscscale_cuda_load_functions(AVFilterContext *ctx)
{
    // Load ctx
    FusedCSCScaleCUDAContext *s = ctx->priv;
    CudaFunctions *cu;
    CUcontext dummy, cuda_ctx; // dummy for congest push/pop context
    int ret;

    // Check CUDA device availbility
    if (!s->hwctx) {
        av_log(ctx, AV_LOG_ERROR, "No CUDA device context available.\n");
        return AVERROR(EINVAL);
    }

    cu        = s->hwctx->internal->cuda_dl; // Load CUDA APIs
    cuda_ctx  = s->hwctx->cuda_ctx;

    ret = CHECK_CU(cu->cuCtxPushCurrent(cuda_ctx));
    if (ret < 0)
        return ret;

    // Load PTX module for this filter
    ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                              ff_vf_fused_cscscale_cuda_ptx_data,
                              ff_vf_fused_cscscale_cuda_ptx_len);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to load fused_cscscale CUDA module.\n");
        goto fail;
    }

    /*  Replace last argument with proper kernel name:
        For passthrough kernel:  fused_cscscale_passthrough_kernel
        For single channel scaling kernel:  onech_scaleonly_kernel
        For only linear scaling kernel:  nv12_linear_kernel
        For only Bicubic kernel:  nv12_bicubic_kernel
        For only lanczos scaling kernel:  nv12_lanczos_kernel
        For actual kernel:       fused_cscscale_kernel */
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func,
                                           s->cu_module,
                                           "nv12_linear_kernel"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR,
               "Failed to find onech_scaleonly_kernel in CUDA module.\n");
        ret = AVERROR(ENOSYS);
        goto fail;
    }

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

/* For now we just copy basic properties from input to output. */
static int fused_cscscale_cuda_config_props(AVFilterLink *outlink)
{
    AVFilterContext *ctx    = outlink->src;
    AVFilterLink    *inlink = ctx->inputs[0];
    FusedCSCScaleCUDAContext *s = ctx->priv;

    FilterLink *inl  = ff_filter_link(inlink);
    FilterLink *outl = ff_filter_link(outlink);

    AVHWFramesContext   *in_frames_ctx;
    AVCUDADeviceContext *device_hwctx;
    int ret;

    if (!inl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Input link has no hw_frames_ctx; CUDA filter requires it.\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;

    if (in_frames_ctx->format != AV_PIX_FMT_CUDA) {
        av_log(ctx, AV_LOG_ERROR,
               "fused_cscscale_cuda expects AV_PIX_FMT_CUDA frames, got %s.\n",
               av_get_pix_fmt_name(in_frames_ctx->format));
        return AVERROR(EINVAL);
    }

    device_hwctx = in_frames_ctx->device_ctx->hwctx;
    s->hwctx     = device_hwctx;
    s->cu_stream = s->hwctx->stream;

    int ow = s->out_w > 0 ? s->out_w : inlink->w;
    int oh = s->out_h > 0 ? s->out_h : inlink->h;

    outlink->w = ow;
    outlink->h = oh;

    // Keep timing/aspect consistent with input
    outlink->time_base           = inlink->time_base;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;

    // Reuse input hw_frames_ctx as our allocation source
    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    av_buffer_unref(&s->frames_ctx);
    s->frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
    if (!s->frames_ctx)
        return AVERROR(ENOMEM);

    // Load PTX and resolve kernel
    ret = fused_cscscale_cuda_load_functions(ctx);
    if (ret < 0)
        return ret;

    av_log(ctx, AV_LOG_VERBOSE,
           "fused_cscscale_cuda: w:%d h:%d (CUDA hwframes, passthrough kernel)\n",
           outlink->w, outlink->h);

    return 0;
}

/* Skeleton: simply forward the incoming CUDA frame. */
static int fused_cscscale_cuda_filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext              *ctx = inlink->dst;
    FusedCSCScaleCUDAContext       *s = ctx->priv;
    AVFilterLink             *outlink = ctx->outputs[0];
    AVFrame                      *out = NULL;
    CudaFunctions                 *cu;
    CUcontext                   dummy;
    CUdeviceptr      src_dev, dst_dev;
    int                           ret = 0;

    int width      = in->width;
    int height     = in->height;
    int dst_w      = s->out_w > 0 ? s->out_w : width;
    int dst_h      = s->out_h > 0 ? s->out_h : height;
    int src_pitch  = in->linesize[0];
    int dst_pitch;

    if (!s->hwctx || !s->cu_func) {
        // If CUDA is not set up, just pass through.
        return ff_filter_frame(outlink, in);
    }

    cu = s->hwctx->internal->cuda_dl;

    out = av_frame_alloc();
    if (!out) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }

    // Allocate a new CUDA frame from hwframes_ctx (same format/size as input)
    ret = av_hwframe_get_buffer(s->frames_ctx, out, 0);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to allocate output CUDA frame: %d\n", ret);
        goto fail;
    }

    out->width  = dst_w;
    out->height = dst_h;
    dst_pitch  = out->linesize[0];

    // Get YUV pointers and pitches
    CUdeviceptr srcY  = (CUdeviceptr)in->data[0];
    CUdeviceptr srcUV = (CUdeviceptr)in->data[1];

    CUdeviceptr dstY  = (CUdeviceptr)out->data[0];
    CUdeviceptr dstUV = (CUdeviceptr)out->data[1];

    int src_pitchY  = in->linesize[0];
    int src_pitchUV = in->linesize[1];

    int dst_pitchY  = out->linesize[0];
    int dst_pitchUV = out->linesize[1];
    
    // Args for testing scaling only
    void *args[] = {
        &srcY,
        &srcUV,
        &dstY,
        &dstUV,
        &width,      // src_w
        &height,     // src_h
        &s->out_w,   // dst_w  (or width if you want same size)
        &s->out_h,   // dst_h
        &src_pitchY,
        &src_pitchUV,
        &dst_pitchY,
        &dst_pitchUV
    };

    /*
    // For now we operate only on plane 0 as a simple test
    src_dev = (CUdeviceptr)in->data[0];
    dst_dev = (CUdeviceptr)out->data[0];

    // Arguments for testing single-channel scaling kernel
    void *args[] = {
        &src_dev,
        &dst_dev,
        &width,
        &height,
        &dst_w,
        &dst_h,
        &src_pitch,
        &dst_pitch
    };
    */

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        goto fail;

    int block_w = 32;
    int block_h = 16;
    int grid_w  = (dst_w + block_w - 1) / block_w;
    int grid_h  = (dst_h + block_h - 1) / block_h;


    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func,
                                      grid_w, grid_h, 1,
                                      block_w, block_h, 1,
                                      0, s->cu_stream,
                                      args, NULL));

    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (ret < 0)
        goto fail;

    // Copy frame side data/metadata
    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;

    av_frame_free(&in);
    return ff_filter_frame(outlink, out);

    fail:
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
}

static av_cold void fused_cscscale_cuda_uninit(AVFilterContext *ctx)
{
    FusedCSCScaleCUDAContext *s = ctx->priv;

    if (s->hwctx && s->cu_module) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        CHECK_CU(cu->cuModuleUnload(s->cu_module));
        s->cu_module = NULL;
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    }

    av_buffer_unref(&s->frames_ctx);
}

static const AVFilterPad fused_cscscale_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = fused_cscscale_cuda_filter_frame,
    },
};

static const AVFilterPad fused_cscscale_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = fused_cscscale_cuda_config_props,
    },
};

const AVFilter ff_vf_fused_cscscale_cuda = {
    .name        = "fused_cscscale_cuda",
    .description = NULL_IF_CONFIG_SMALL(
        "Fused color space conversion and scaling on CUDA (skeleton, pass-through)."),

    .priv_size   = sizeof(FusedCSCScaleCUDAContext),
    .priv_class  = &fused_cscscale_cuda_class,

    FILTER_INPUTS (fused_cscscale_cuda_inputs),
    FILTER_OUTPUTS(fused_cscscale_cuda_outputs),

    // We accept CUDA frames only.
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),

    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
