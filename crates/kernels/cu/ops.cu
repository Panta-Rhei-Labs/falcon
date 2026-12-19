#include "common.cuh"

extern "C" int gemm(cublasHandle_t handle, B *out, const B *x, const B *w,
                    int rows, int in, int cols) {
    const float one = 1, zero = 0;
    // Row-major x * transpose(w), expressed in cuBLAS column-major order.
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, in,
                        &one, w, CUDA_R_16BF, in, x, CUDA_R_16BF, in,
                        &zero, out, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
}

// Normalize one row. The optional residual and scalar implement Gemma’s post-norm.
__global__ void rms_kernel(B *out, const B *in, const B *scale,
                           const B *residual, const B *scalar, int width) {
    const int base = blockIdx.x * width;
    float ss = 0;
    for (int i = threadIdx.x; i < width; i += BLOCK) {
        float x = in[base+i];
        ss += x*x;
    }
    float inv = rsqrtf(reduce(ss) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += BLOCK) {
        B y = B(float(in[base+i]) * inv * (scale ? float(scale[i]) : 1.f));
        if (residual) y = y + residual[base+i];
        if (scalar) y = y * *scalar;
        out[base+i] = y;
    }
}

extern "C" int rms(B *out, const B *in, const B *scale, const B *residual,
                   const B *scalar, int rows, int width) {
    rms_kernel<<<rows, BLOCK>>>(out, in, scale, residual, scalar, width);
    return cudaGetLastError();
}

__global__ void rotary_kernel(B *data, int heads, int dim, int pos) {
    int j = threadIdx.x;
    int half_dim = dim / 2;
    if (j >= (dim == 512 ? 64 : half_dim)) return;
    float theta = dim == 512 ? 1000000.f : 10000.f;
    float angle = (pos + blockIdx.x/heads) * powf(theta, -2.f*j/dim);
    float s, c;
    sincosf(angle, &s, &c);
    B *a = data + blockIdx.x*dim + j;
    float x = a[0], y = a[half_dim];
    a[0] = B(x*c - y*s);
    a[half_dim] = B(y*c + x*s);
}

extern "C" int rotary(B *x, int rows, int heads, int dim, int pos) {
    rotary_kernel<<<rows*heads, dim/2>>>(x, heads, dim, pos);
    return cudaGetLastError();
}

__global__ void gate_kernel(B *gate, const B *up, int width, int stride) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < width) {
        float x = gate[row*width+i];
        B activation = B(0.5f*x*(1.f+tanhf(0.7978845608f*(x+0.044715f*x*x*x))));
        gate[row*width+i] = activation * up[row*stride+i];
    }
}

extern "C" int gate(B *g, const B *up, int rows, int width, int stride) {
    // Each column is independent, including at batch size one.
    gate_kernel<<<dim3((width+BLOCK-1)/BLOCK, rows), BLOCK>>>(g,up,width,stride);
    return cudaGetLastError();
}

__global__ void scale_kernel(B *x, const B *identity, float factor, int n) {
    int i = blockIdx.x*BLOCK+threadIdx.x;
    if (i < n) {
        B y = x[i];
        if (identity) y = y + identity[i] * B(16.f);
        x[i] = B(float(y)*factor);
    }
}

extern "C" int scale(B *x, const B *id, float factor, int n) {
    scale_kernel<<<(n+BLOCK-1)/BLOCK, BLOCK>>>(x,id,factor,n);
    return cudaGetLastError();
}
