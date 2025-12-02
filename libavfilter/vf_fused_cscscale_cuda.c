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

typedef enum {
    INTERP_BILINEAR = 0,
    INTERP_BICUBIC,
    INTERP_LANCZOS,
} InterpMode;

typedef enum {
    TONEMAP_NONE = 0,
    TONEMAP_REINHARD,
} TonemapMode;

typedef enum {
    MATRIX_AUTO = 0,
    MATRIX_BT709,
    MATRIX_BT2020,
} MatrixMode;

typedef enum {
    TRC_AUTO = 0,
    TRC_BT709,
    TRC_PQ,
    TRC_HLG,
} TrcMode;


typedef struct FusedCSCScaleCUDAContext {
    const AVClass *class;

    // CUDA / HW context
    AVCUDADeviceContext *hwctx;
    CUmodule             cu_module;
    CUfunction           cu_func;
    CUstream             cu_stream;

    int out_w;
    int out_h;
    enum AVPixelFormat sw_format;
    int interp_mode;     // 0 bilinear, 1 bicubic, 2 lanczos
    int tonemap_mode;    // 0 none, 1 reinhard
    int matrix_mode;     // 0 auto, 1 bt709, 2 bt2020
    int trc_mode;        // 0 auto, 1 bt709, 2 pq, 3 hlg


    // HW frames context we allocate from (currently just reuses input's)
    AVBufferRef *frames_ctx;
} FusedCSCScaleCUDAContext;

/* logging helper functions */
static const char *interp_name(int mode)
{
    switch (mode) {
    case INTERP_BILINEAR:
        return "bilinear";
    case INTERP_BICUBIC:
        return "bicubic";
    case INTERP_LANCZOS:
        return "lanczos";
    default:
        return "unknown";
    }
}

static const char *tonemap_name(int mode)
{
    switch (mode) {
    case TONEMAP_NONE:
        return "none";
    case TONEMAP_REINHARD:
        return "reinhard";
    default:
        return "unknown";
    }
}

static const char *matrix_name(int mode)
{
    switch (mode) {
    case MATRIX_AUTO:
        return "auto";
    case MATRIX_BT709:
        return "bt709";
    case MATRIX_BT2020:
        return "bt2020";
    default:
        return "unknown";
    }
}

static const char *trc_name(int mode)
{
    switch (mode) {
    case TRC_AUTO:
        return "auto";
    case TRC_BT709:
        return "bt709";
    case TRC_PQ:
        return "pq";
    case TRC_HLG:
        return "hlg";
    default:
        return "unknown";
    }
}

#define OFFSET(x) offsetof(FusedCSCScaleCUDAContext, x)
#define FLAGS (AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM)

static const AVOption fused_cscscale_cuda_options[] = {
    { "out_w", "Output video width",
      OFFSET(out_w), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "out_h", "Output video height",
      OFFSET(out_h), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    
    { "format", "Output SW pixel format",
      OFFSET(sw_format), AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NONE },
      INT_MIN, INT_MAX, FLAGS },

    /* interpolation mode: bilinear / bicubic / lanczos */
    { "interp", "Interpolation mode",
      OFFSET(interp_mode), AV_OPT_TYPE_INT,
      { .i64 = INTERP_BILINEAR }, 0, 2, FLAGS, "interp" },
        { "bilinear", "bilinear interpolation",
          0, AV_OPT_TYPE_CONST, { .i64 = INTERP_BILINEAR }, 0, 0, FLAGS, "interp" },
        { "bicubic",  "bicubic interpolation",
          0, AV_OPT_TYPE_CONST, { .i64 = INTERP_BICUBIC },  0, 0, FLAGS, "interp" },
        { "lanczos",  "Lanczos interpolation",
          0, AV_OPT_TYPE_CONST, { .i64 = INTERP_LANCZOS },  0, 0, FLAGS, "interp" },

    /* tone mapping: none / reinhard */
    { "tonemap", "Tone mapping operator",
      OFFSET(tonemap_mode), AV_OPT_TYPE_INT,
      { .i64 = TONEMAP_REINHARD }, 0, 1, FLAGS, "tonemap" },
        { "none",     "no tone mapping",
          0, AV_OPT_TYPE_CONST, { .i64 = TONEMAP_NONE },     0, 0, FLAGS, "tonemap" },
        { "reinhard", "Reinhard global tone mapping",
          0, AV_OPT_TYPE_CONST, { .i64 = TONEMAP_REINHARD }, 0, 0, FLAGS, "tonemap" },

    /* color matrix override: auto / bt709 / bt2020 */
    { "matrix", "Color matrix override",
      OFFSET(matrix_mode), AV_OPT_TYPE_INT,
      { .i64 = MATRIX_AUTO }, 0, 2, FLAGS, "matrix" },
        { "auto",   "use input color primaries",
          0, AV_OPT_TYPE_CONST, { .i64 = MATRIX_AUTO },   0, 0, FLAGS, "matrix" },
        { "bt709",  "BT.709 YUV<->RGB matrix",
          0, AV_OPT_TYPE_CONST, { .i64 = MATRIX_BT709 },  0, 0, FLAGS, "matrix" },
        { "bt2020","BT.2020 YUV<->RGB matrix",
          0, AV_OPT_TYPE_CONST, { .i64 = MATRIX_BT2020 }, 0, 0, FLAGS, "matrix" },

    /* transfer curve override: auto / bt709 / pq / hlg */
    { "trc", "Transfer curve override",
      OFFSET(trc_mode), AV_OPT_TYPE_INT,
      { .i64 = TRC_AUTO }, 0, 3, FLAGS, "trc" },
        { "auto",  "use frame color_trc",
          0, AV_OPT_TYPE_CONST, { .i64 = TRC_AUTO },  0, 0, FLAGS, "trc" },
        { "bt709", "BT.709 gamma curve",
          0, AV_OPT_TYPE_CONST, { .i64 = TRC_BT709 }, 0, 0, FLAGS, "trc" },
        { "pq",    "PQ (SMPTE ST 2084) transfer",
          0, AV_OPT_TYPE_CONST, { .i64 = TRC_PQ },    0, 0, FLAGS, "trc" },
        { "hlg",   "HLG (ARIB B-67) transfer",
          0, AV_OPT_TYPE_CONST, { .i64 = TRC_HLG },   0, 0, FLAGS, "trc" },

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
                                           "fused_cscscale_kernel"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR,
               "Failed to find fused_cscscale_kernel in CUDA module.\n");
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
    outlink->format = AV_PIX_FMT_CUDA;
    s->sw_format    = AV_PIX_FMT_RGBA;   // fused kernel outputs RGBA


    // Keep timing/aspect consistent with input
    outlink->time_base           = inlink->time_base;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;

    // Create a new CUDA hwframe context for RGBA output
    AVHWFramesContext *out_frames_ctx;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames_ctx->device_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    out_frames_ctx = (AVHWFramesContext*)outl->hw_frames_ctx->data;
    out_frames_ctx->format    = AV_PIX_FMT_CUDA;
    out_frames_ctx->sw_format = AV_PIX_FMT_RGBA;  // fused kernel writes RGBA
    out_frames_ctx->width     = ow;
    out_frames_ctx->height    = oh;

    ret = av_hwframe_ctx_init(outl->hw_frames_ctx);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to init output CUDA hwframe\n");
        return ret;
    }

    // Save
    av_buffer_unref(&s->frames_ctx);
    s->frames_ctx = av_buffer_ref(outl->hw_frames_ctx);

    // Load PTX and resolve kernel
    ret = fused_cscscale_cuda_load_functions(ctx);
    if (ret < 0)
        return ret;

    av_log(ctx, AV_LOG_INFO,
       "fused_cscscale_cuda config: out_w=%d out_h=%d "
       "interp=%s tonemap=%s matrix=%s trc=%s\n",
       ow, oh,
       interp_name(s->interp_mode),
       tonemap_name(s->tonemap_mode),
       matrix_name(s->matrix_mode),
       trc_name(s->trc_mode));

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
    int prim       = in->color_primaries;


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

    CUdeviceptr dstRGB = (CUdeviceptr)out->data[0];
    int pitchRGB       = out->linesize[0];

    int src_pitchY  = in->linesize[0];
    int src_pitchUV = in->linesize[1];
   
    // Interpolation mode from user
    int interp_mode = s->interp_mode;

    // Determine transfer curve
    int transfer_curve = s->trc_mode;
    if (transfer_curve == TRC_AUTO) {
        transfer_curve = in->color_trc;
    } else {
        switch (s->trc_mode) {
        case TRC_BT709:
            transfer_curve = AVCOL_TRC_BT709;
            break;
        case TRC_PQ:
            transfer_curve = AVCOL_TRC_SMPTEST2084; // PQ
            break;
        case TRC_HLG:
            transfer_curve = AVCOL_TRC_ARIB_STD_B67; // HLG
            break;
        default:
            transfer_curve = AVCOL_TRC_UNSPECIFIED;
            break;
        }
    }   

    // Determine color matrix
    int matrix_mode = s->matrix_mode;
    if (matrix_mode == MATRIX_AUTO) {
        if (in->color_primaries == AVCOL_PRI_BT2020)
            matrix_mode = MATRIX_BT2020;
        else
            matrix_mode = MATRIX_BT709;
    }
    // Tone mapping selection
    int tonemap_mode = s->tonemap_mode;

    void *args[] = {
        &srcY,
        &srcUV,
        &dstRGB,
        &width, 
        &height,
        &dst_w, 
        &dst_h,
        &src_pitchY,
        &src_pitchUV,
        &pitchRGB, 
        &interp_mode,
        &transfer_curve,
        &matrix_mode,
        &tonemap_mode
    };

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

    // According to config, modify metadata
    if (s->matrix_mode != MATRIX_AUTO) {
        switch (s->matrix_mode) {
        case MATRIX_BT709:
            out->color_primaries = AVCOL_PRI_BT709;
            out->colorspace      = AVCOL_SPC_BT709;
            break;
        case MATRIX_BT2020:
            out->color_primaries = AVCOL_PRI_BT2020;
            out->colorspace      = AVCOL_SPC_BT2020_NCL;
            break;
        }
    } else {
        if (in->color_primaries == AVCOL_PRI_BT2020) {
            out->color_primaries = AVCOL_PRI_BT2020;
            out->colorspace      = AVCOL_SPC_BT2020_NCL;
        } else {
            out->color_primaries = AVCOL_PRI_BT709;
            out->colorspace      = AVCOL_SPC_BT709;
        }
    }

    if (s->trc_mode != TRC_AUTO) {
        switch (s->trc_mode) {
        case TRC_BT709:
            out->color_trc = AVCOL_TRC_BT709;
            break;
        case TRC_PQ:
            out->color_trc = AVCOL_TRC_SMPTEST2084;
            break;
        case TRC_HLG:
            out->color_trc = AVCOL_TRC_ARIB_STD_B67;
            break;
        }
    } else {
        // Use in->color_trc as transfer_curve
        // Do nothing
    }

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
