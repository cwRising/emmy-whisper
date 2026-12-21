// Host stand-ins for the CUDA runtime, so csrc/logmel_kernel.cu can run on a CPU in CI (one thread per block).
#pragma once
#include <cmath>
#include <cstring>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
typedef int cudaError_t; typedef void* cudaStream_t; enum { cudaSuccess = 0 };
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint3 { unsigned x, y, z; };
static uint3 blockIdx, threadIdx; static dim3 blockDim;
inline int __float_as_int(float f){int i; std::memcpy(&i,&f,4); return i;}
inline float __int_as_float(int i){float f; std::memcpy(&f,&i,4); return f;}
inline void sincospif(float x, float* s, float* c){*s=std::sin(x*3.14159265f);*c=std::cos(x*3.14159265f);}
template<class T> inline T __ldg(const T* p){return *p;}
inline int atomicMax(int* a, int v){int o=*a; if(v>o)*a=v; return o;}
inline void __syncthreads(){}
inline cudaError_t cudaGetLastError(){return 0;}
