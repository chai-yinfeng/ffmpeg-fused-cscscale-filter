/*
 * Fused color space conversion + scaling CUDA filter (skeleton)
 *
 * Current version is a pass-through CUDA filter:
 * it accepts CUDA frames and forwards them unchanged.
 * This is only for bring-up and build / registration testing.
 *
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

#include "avfilter.h"
#include "filters.h"
#include "video.h"

typedef struct FusedCSCScaleCUDAContext {
    const AVClass *class;

    // For future use: logical output size, sw format, etc.
    int out_w;
    int out_h;
    enum AVPixelFormat sw_format;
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

/* For now we just copy basic properties from input to output. */
static int fused_cscscale_cuda_config_props(AVFilterLink *outlink)
{
    AVFilterContext *ctx    = outlink->src;
    AVFilterLink    *inlink = ctx->inputs[0];

    FilterLink *inl  = ff_filter_link(inlink);
    FilterLink *outl = ff_filter_link(outlink);

    outlink->w  = inlink->w;
    outlink->h  = inlink->h;

    // Keep timing/aspect consistent with input
    outlink->time_base           = inlink->time_base;
    outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;

    // Pass the input hardware frame context to the output link
    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    // NOTE: AVFilterLink no longer exposes frame_rate in this version,
    // so we do not touch it here.

    return 0;
}

/* Skeleton: simply forward the incoming CUDA frame. */
static int fused_cscscale_cuda_filter_frame(AVFilterLink *inlink, AVFrame *frame)
{
    AVFilterContext *ctx     = inlink->dst;
    AVFilterLink    *outlink = ctx->outputs[0];

    // Later we will:
    //   - inspect frame->data / frame->hw_frames_ctx,
    //   - launch our fused CUDA kernel,
    //   - produce a new output frame.
    // For now: pass-through.
    return ff_filter_frame(outlink, frame);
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
