#include "common.cuh"

struct Winner {
    float score;
    unsigned id;
};

__device__ Winner best(Winner a, Winner b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

template<bool FINAL>
__global__ void select_kernel(const B *logits, Winner *partial, unsigned *ids = nullptr) {
    partial += blockIdx.y * 1024;
    __shared__ Winner block[BLOCK];
    int i = threadIdx.x;
    Winner winner{-INFINITY, 0xffffffffu};
    if (FINAL) {
        for (int j = i; j < 1024; j += BLOCK) winner = best(winner, partial[j]);
    } else {
        unsigned id = blockIdx.x * BLOCK + i;
        float value = float(logits[blockIdx.y*262144+id]);
        winner = isfinite(value) ? Winner{30.f*tanhf(value/30.f),id}
                                 : Winner{INFINITY,0xffffffffu};
    }
    block[i] = winner;
    __syncthreads();
    for (int step = BLOCK/2; step > 0; step >>= 1) {
        if (i < step) block[i] = best(block[i],block[i+step]);
        __syncthreads();
    }
    if (!i) {
        if (FINAL && ids) ids[blockIdx.y] = block[0].id;
        else partial[blockIdx.x] = block[0];
    }
}

// Reduce all verifier rows before the single blocking device-to-host copy.
extern "C" int greedy_ids(const B *logits, Winner *partial, unsigned *out, int rows) {
    static_assert(sizeof(Winner) == 8);
    unsigned *ids = reinterpret_cast<unsigned*>(partial+rows*1024);
    select_kernel<false><<<dim3(1024,rows), BLOCK>>>(logits,partial);
    if (auto err=cudaGetLastError()) return err;
    select_kernel<true><<<dim3(1,rows), BLOCK>>>(logits,partial,ids);
    if (auto err=cudaGetLastError()) return err;
    return cudaMemcpy(out, ids, rows*sizeof(*ids), cudaMemcpyDeviceToHost);
}

// Rank the 2,048 cluster logits in shared memory. Lower cluster IDs break ties.
__global__ void top_clusters(const B *logits, unsigned *indices) {
    __shared__ Winner slots[2048];
    unsigned t = threadIdx.x;
    for (unsigned i=t; i<2048; i+=1024)
        slots[i] = Winner{float(logits[i]),i};
    __syncthreads();
    for (unsigned width=2; width<=2048; width*=2) {
        for (unsigned step=width/2; step; step/=2) {
            unsigned left = 2*t-(t & (step-1));
            unsigned right = left+step;
            Winner a=slots[left], b=slots[right];
            if ((best(a,b).id == b.id) != bool(left & width)) {
                slots[left]=b;
                slots[right]=a;
            }
            __syncthreads();
        }
    }
    if (t<32) indices[t]=slots[t].id;
}

// Four warps score four canonical vocabulary rows. Only the 4,096 rows
// in the selected 32 clusters are read. There is no assistant logit cap.
__global__ void score_cluster(const B *x, const B *w, const unsigned *order,
                              const unsigned *clusters, Winner *partial) {
    __shared__ Winner candidates[4];
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;
    unsigned index=4*blockIdx.x+warp;
    unsigned id=order[128*clusters[index/128]+index%128];
    float dot=0;
    #pragma unroll
    for (unsigned i=lane; i<256; i+=32) dot+=float(x[i])*float(w[256*id+i]);
    dot=warp_sum(dot);
    if (!lane) candidates[warp]=isfinite(dot) ? Winner{float(B(dot)),id}
                                              : Winner{INFINITY,0xffffffffu};
    __syncthreads();
    if (!threadIdx.x)
        partial[blockIdx.x]=best(best(candidates[0],candidates[1]),
                                 best(candidates[2],candidates[3]));
}

extern "C" int sparse_id(const B *x, const B *w, const unsigned *order,
                         const B *logits, unsigned *clusters, Winner *partial, unsigned *id) {
    top_clusters<<<1,1024>>>(logits,clusters);
    score_cluster<<<1024,128>>>(x,w,order,clusters,partial);
    select_kernel<true><<<1,BLOCK>>>(nullptr,partial);
    return cudaMemcpy(id,&partial[0].id,sizeof(*id),cudaMemcpyDeviceToHost);
}
