#pragma once

#include "common.cuh"

bool ggml_cuda_trellis_embed_supported(const ggml_tensor * op);
void ggml_cuda_op_trellis_embed(ggml_backend_cuda_context & ctx, ggml_tensor * op);
