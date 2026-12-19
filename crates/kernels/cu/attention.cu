#include "common.cuh"

constexpr int TILE = 64;
template<int dim, int heads=8>
__global__ void attention_kernel(B *out, const B *q, const B *k, const B *v,
                                 int pos, float *tiles = nullptr) {
    constexpr bool split = heads == 4;
    __shared__ float scores[split ? TILE : 2048];
    int t = threadIdx.x, row = blockIdx.x/heads, head = blockIdx.x%heads;
    int end = pos + row + 1;
    int begin = dim == 256 ? max(0,end-512) : 0;
    if constexpr (split) {
        begin += blockIdx.y * TILE;
        end = min(end, begin+TILE);
        k += begin*2*dim;
        v += begin*2*dim;
        end -= begin;
        begin = 0;
        tiles += (head*gridDim.y+blockIdx.y)*(dim+2);
    }
    q += blockIdx.x * dim;
    k += (head/(heads/2))*dim;
    v += (head/(heads/2))*dim;
    // Each warp reuses the same query across all of its keys.
    float query[dim/32];
    #pragma unroll
    for (int i = 0; i < dim/32; ++i)
        query[i] = float(q[32*i + t%32]);
    #pragma unroll 2
    for (int j = begin + t/32; j < end; j += WARPS) {
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < dim/32; ++i)
            dot += query[i] * float(k[j*2*dim + 32*i + t%32]);
        dot = warp_sum(dot);
        if (t%32 == 0) scores[j] = dot;
    }
    __syncthreads();
    float peak = -INFINITY;
    for (int j = begin+t; j < end; j += BLOCK) peak = fmaxf(peak,scores[j]);
    peak = reduce<true>(peak);
    float sum = 0;
    for (int j = begin+t; j < end; j += BLOCK) {
        scores[j] = expf(scores[j]-peak);
        sum += scores[j];
    }
    float total = reduce(sum);
    if constexpr (split) {
        if (!t) {
            tiles[dim] = peak;
            tiles[dim+1] = total;
        }
    }
    float inv = 1.f / total;
    for (int i = t; i < dim; i += BLOCK) {
        float acc = 0;
        // Keep the FP32 sum in position order while overlapping value loads.
        #pragma unroll 16
        for (int j = begin; j < end; ++j)
            acc += scores[j]*float(v[j*2*dim+i]);
        if constexpr (split) tiles[i] = acc;
        else out[blockIdx.x*dim+i] = B(acc*inv);
    }
}

template<bool unpack>
__global__ void group_heads(B *dst, const B *src, int rows, int dim) {
    unsigned row=blockIdx.x/2, group=blockIdx.x%2;
    for (unsigned i=threadIdx.x;i<4*dim;i+=BLOCK) {
        unsigned packed=(group*rows+row)*4*dim+i;
        unsigned plain=blockIdx.x*4*dim+i;
        if (unpack) dst[plain]=src[packed];
        else dst[packed]=src[plain];
    }
}

// Prefill and verification amortize the cost of writing the score matrix.
// Layout is [KV head, row, query within group, key position].
__global__ void causal_softmax(B *prob, const float *scores, int rows, int length, int pitch, int dim) {
    int t = threadIdx.x;
    int end = length-rows+(blockIdx.x/4)%rows+1;
    int begin = dim == 256 ? max(0,end-512) : 0;
    int base = blockIdx.x*pitch;
    float peak = -INFINITY;
    for (int j=begin+t; j<end; j+=BLOCK) peak=fmaxf(peak,scores[base+j]);
    peak=reduce<true>(peak);
    float sum=0;
    float x[4]={};
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int j=t+i*BLOCK;
        if (j>=begin && j<end) x[i]=expf(scores[base+j]-peak);
        sum+=x[i];
    }
    float inv=1.f/reduce(sum);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int j=t+i*BLOCK;
        if (j<length) prob[base+j]=B(x[i]*inv);
    }
}

// Q is dead after QK. Reuse its storage for BF16 probabilities.
// Each batch handles one KV head. Query and output columns are interleaved.
extern "C" int matrix_attention(cublasHandle_t handle, B *out, B *q, const B *k,
                       const B *v, float *scores, int rows, int dim, int length) {
    const float one=1,zero=0;
    if (length > 4*BLOCK || rows > length || rows < 1) return cudaErrorInvalidValue;
    const int pitch=(length+15)&~15;
    const int stride=rows*4*pitch;
    // Four query heads per token are contiguous within each group but
    // separated by the other group between tokens. Pack Q into out first.
    group_heads<false><<<rows*2,BLOCK>>>(out,q,rows,dim);
    if (auto err=cudaGetLastError()) return err;
    auto status = cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
        length,rows*4,dim,&one,k,CUDA_R_16BF,dim*2,dim,out,CUDA_R_16BF,dim,rows*4*dim,
        &zero,scores,CUDA_R_32F,pitch,stride,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    causal_softmax<<<rows*8,BLOCK>>>(q,scores,rows,length,pitch,dim);
    if (auto err = cudaGetLastError()) return err;
    status = cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
        dim,rows*4,length,&one,v,CUDA_R_16BF,dim*2,dim,q,CUDA_R_16BF,pitch,stride,
        &zero,scores,CUDA_R_16BF,dim,rows*4*dim,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    group_heads<true><<<rows*2,BLOCK>>>(out,reinterpret_cast<B*>(scores),rows,dim);
    return cudaGetLastError();
}
extern "C" int attention(B *out, const B *q, const B *k, const B *v,
                         int rows, int dim, int pos) {
    if (dim == 256)
        attention_kernel<256><<<8*rows, BLOCK>>>(out,q,k,v,pos);
    else if (dim == 512)
        attention_kernel<512><<<8*rows, BLOCK>>>(out,q,k,v,pos);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// Merge independently stabilized softmax numerators and denominators. Only
// the four assistant heads split across positions. Target arithmetic is unchanged.
template<int dim>
__global__ void merge_tiles(B *out, const float *tiles, int count) {
    int head = blockIdx.x, t = threadIdx.x;
    constexpr int stride = dim+2;
    tiles += head*count*stride;
    __shared__ float weights[2048/TILE];
    float peak = t < count ? tiles[t*stride+dim] : -INFINITY;
    float maximum = reduce<true>(peak);
    float denom = 0;
    if (t < count) {
        weights[t] = expf(peak-maximum);
        denom = tiles[t*stride+dim+1] * weights[t];
    }
    float inv = 1.f / reduce(denom);
    for (int i=t; i<dim; i+=BLOCK) {
        float acc=0;
        for (int j=0; j<count; ++j) acc += weights[j]*tiles[j*stride+i];
        out[head*dim+i] = B(acc*inv);
    }
}

// Rotate at the first unprocessed position and read only committed KV.
extern "C" int cross_attention(B *out, const B *q, const B *k, const B *v,
                               int dim, int length, float *tiles) {
    int count = ((dim == 256 ? min(length,512) : length)+TILE-1)/TILE;
    if (dim == 256) {
        attention_kernel<256,4><<<dim3(4,count), BLOCK>>>(out,q,k,v,length-1,tiles);
        merge_tiles<256><<<4,BLOCK>>>(out,tiles,count);
    } else if (dim == 512) {
        attention_kernel<512,4><<<dim3(4,count), BLOCK>>>(out,q,k,v,length-1,tiles);
        merge_tiles<512><<<4,BLOCK>>>(out,tiles,count);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
