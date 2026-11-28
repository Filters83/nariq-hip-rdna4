#include "trellis-embed.cuh"

namespace {

struct embed_args {
    const uint32_t * codes;
    const int32_t * ids;
    const half * s16;
    const float * pre;
    const float * post;
    const int32_t * gather;
    float * dst;
    int width, rows, row0, vocab;
    int len, run, m;
    float norm_run, norm_m;
};

template<int BITS>
__global__ void k_trellis_embed(embed_args a) {
    using namespace trellis_hip;
    const int id = a.ids[blockIdx.y];
    if (id < 0 || id >= a.vocab) {
        return;
    }
    const int row = a.gather ? a.gather[id] - a.row0 : id;
    if (row < 0 || row >= a.rows) {
        return;
    }
    const int first = blockIdx.x * a.len;
    const int len = min(a.len, a.width - first);
    const uint32_t * tiles = a.codes + int64_t(row / 16) * (a.width / 16) * (8 * BITS);
    float * out = a.dst + int64_t(blockIdx.y) * a.width + first;

    extern __shared__ float scratch[];
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        const int col = first + i;
        const int p = ring_pos(row % 16, col % 16);
        const int start = ((p + 1) * BITS - 16 + 256 * BITS) % (256 * BITS);
        const float value = grid_value(state_at<BITS>(tiles + (col / 16) * (8 * BITS), start / 32, start % 32));
        const float scaled = value * __half2float(a.s16[col / 16]);
        if (a.m == 0) {
            out[i] = scaled * (a.pre[col] * a.post[row]);
        } else {
            scratch[i] = scaled;
        }
    }
    if (a.m == 0) {
        return;
    }
    __syncthreads();
    float * buf = scratch;
    if (a.m > 1) {
        buf += len;
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            float sum = 0.0f;
            for (int b = 0; b < a.m; ++b) {
                const float x = scratch[b * a.run + i % a.run];
                sum += paley_entry(a.m, b, i / a.run) > 0 ? x : -x;
            }
            buf[i] = sum * a.norm_m;
        }
        __syncthreads();
    }
    for (int h = 1; h < a.run; h *= 2) {
        for (int i = threadIdx.x; i < len / 2; i += blockDim.x) {
            const int lo = 2 * i - (i & (h - 1));
            const float x = buf[lo], y = buf[lo + h];
            buf[lo] = x + y;
            buf[lo + h] = x - y;
        }
        __syncthreads();
    }
    const float post = a.post[row];
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        out[i] = (buf[i] * a.norm_run) * (a.pre[first + i] * post);
    }
}

} // namespace

bool ggml_cuda_trellis_embed_supported(const ggml_tensor * op) {
    const auto * w = op->src[0];
    const auto * d = (const int32_t *) op->op_params;
    if (!ggml_is_trellis_type(w->type) || d[0] != 0 ||
        w->ne[0] > INT32_MAX || w->ne[1] > INT32_MAX || op->ne[1] > 65535 ||
        !ggml_trellis_desc_supported(w->ne[0], w->ne[1], d, 7 + d[6])) {
        return false;
    }
    for (int i = 0; i <= 5; ++i) {
        if (op->src[i] && !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    if (d[3] == 0) {
        return true;
    }
    if (d[3] == 1) {
        return d[4] <= 12288;
    }
    const auto len = w->ne[0] / d[5];
    const int m = ggml_trellis_hadfull_m(len);
    return m > 0 && len <= (m == 1 ? 12288 : 6144);
}

void ggml_cuda_op_trellis_embed(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const auto * w = op->src[0];
    const auto * gather = op->src[5];
    const auto * d = (const int32_t *) op->op_params;
    const int width = (int) w->ne[0];
    const int len = d[3] == 0 ? 256 : (d[3] == 1 ? d[4] : width / d[5]);
    const int m = d[3] == 2 ? ggml_trellis_hadfull_m(len) : d[3];
    const int run = m > 0 ? len / m : 1;
    const auto norm = [](int n) { return (float) std::pow((double) n, -0.5); };
    const embed_args args{
        (const uint32_t *) w->data, (const int32_t *) op->src[1]->data, (const half *) op->src[2]->data,
        (const float *) op->src[3]->data, (const float *) op->src[4]->data,
        gather ? (const int32_t *) gather->data : nullptr, (float *) op->data,
        width, (int) w->ne[1], gather ? d[GGML_TRELLIS_BAND_ROW0] : 0, (int) (gather ? gather->ne[0] : w->ne[1]),
        len, run, m, norm(run), norm(m > 0 ? m : 1),
    };
    const dim3 grid((width + len - 1) / len, op->ne[1]);
    const int threads = len <= 128 ? 128 : 256;
    const size_t lds = m == 0 ? 0 : sizeof(float) * len * (m > 1 ? 2 : 1);
    auto stream = ctx.stream();
    switch (w->type) {
        case GGML_TYPE_TRL1: k_trellis_embed<1><<<grid, threads, lds, stream>>>(args); break;
        case GGML_TYPE_TRL2: k_trellis_embed<2><<<grid, threads, lds, stream>>>(args); break;
        case GGML_TYPE_TRL3: k_trellis_embed<3><<<grid, threads, lds, stream>>>(args); break;
        case GGML_TYPE_TRL4: k_trellis_embed<4><<<grid, threads, lds, stream>>>(args); break;
        case GGML_TYPE_TRL5: k_trellis_embed<5><<<grid, threads, lds, stream>>>(args); break;
        case GGML_TYPE_TRL6: k_trellis_embed<6><<<grid, threads, lds, stream>>>(args); break;
        default: GGML_ABORT("invalid Trellis embedding type");
    }
}
