#include "common.cuh"

__global__ void combine_kernel(B *dst, const B *embedding, const B *state) {
    int i = blockIdx.x*BLOCK+threadIdx.x;
    dst[i] = B(float(embedding[i])*50.5f);
    dst[i+2560] = state[i];
}

extern "C" int combine(B *out, const B *embedding, const B *state) {
    combine_kernel<<<10,BLOCK>>>(out,embedding,state);
    return cudaGetLastError();
}

// Pass a chunk of indices as kernel arguments, avoiding a separate transfer.
// The largest per-layer embedding row lies beyond a signed 32-bit offset.
struct TokenIds { unsigned id[256], slot[256]; };

__global__ void embed_kernel(B *x, B *a, const B *head, const B *lookup, TokenIds ids) {
    constexpr int H = 2560, FEATURES = 10752;
    int row = blockIdx.y;
    size_t id = ids.id[row];
    int i = blockIdx.x*BLOCK + threadIdx.x;
    if (i < H) x[row*H+i] = B(float(head[id*H+i])*50.5f);
    a[row*FEATURES+i] = lookup[size_t(ids.slot[row])*FEATURES+i];
}

extern "C" int embed(B *x, B *a, const B *head, const B *lookup,
                      const unsigned *ids, const unsigned *slots, int rows) {
    if (rows < 1 || rows > 256) return cudaErrorInvalidValue;
    TokenIds tokens{};
    std::memcpy(tokens.id, ids, sizeof(unsigned)*rows);
    std::memcpy(tokens.slot, slots, sizeof(unsigned)*rows);
    embed_kernel<<<dim3(10752/BLOCK, rows),BLOCK>>>(x,a,head,lookup,tokens);
    return cudaGetLastError();
}
