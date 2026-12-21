#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
static NSString *src = @
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void rd(device const float4 *a [[buffer(0)]], device float *o [[buffer(1)]], constant uint &n [[buffer(2)]],"
"  uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {"
"  float4 s = 0; for (uint i = gid; i < n; i += gs) s += a[i]; if (s.x == 1234.5f) o[gid] = s.y + s.z + s.w; }\n"
"kernel void rdw(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]], constant uint &n [[buffer(2)]],"
"  uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) { for (uint i = gid; i < n; i += gs) b[i] = a[i]*1.0001f; }\n"
"kernel void fma32(device float *o [[buffer(0)]], uint gid [[thread_position_in_grid]]) {"
"  float4 a = float4(gid)*1e-9f, b = a + 1e-9f, c = a + 2e-9f, d = a + 3e-9f; const float4 m = 0.999f, k = 1e-7f;"
"  for (int i = 0; i < 4096; i++) { a = fma(a,m,k); b = fma(b,m,k); c = fma(c,m,k); d = fma(d,m,k); }"
"  o[gid] = dot(a+b+c+d, 1.0f); }\n"
"kernel void fma16(device half *o [[buffer(0)]], uint gid [[thread_position_in_grid]]) {"
"  half4 a = half4(gid&7)*0.001h, b = a + 0.001h, c = a + 0.002h, d = a + 0.003h; const half4 m = 0.999h, k = 0.0001h;"
"  for (int i = 0; i < 4096; i++) { a = fma(a,m,k); b = fma(b,m,k); c = fma(c,m,k); d = fma(d,m,k); }"
"  o[gid] = dot(a+b+c+d, 1.0h); }\n"
"kernel void mma16(device float *o [[buffer(0)]], uint gid [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {"
"  simdgroup_half8x8 A = make_filled_simdgroup_matrix<half,8,8>(0.01h), B = make_filled_simdgroup_matrix<half,8,8>(0.02h);"
"  simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float,8,8>(0), C1=C0, C2=C0, C3=C0;"
"  for (int i = 0; i < 2048; i++) { simdgroup_multiply_accumulate(C0,A,B,C0); simdgroup_multiply_accumulate(C1,A,B,C1);"
"    simdgroup_multiply_accumulate(C2,A,B,C2); simdgroup_multiply_accumulate(C3,A,B,C3); }"
"  threadgroup float t[64*4]; simdgroup_store(C0,t,8); simdgroup_store(C1,t+64,8); simdgroup_store(C2,t+128,8); simdgroup_store(C3,t+192,8);"
"  if (l == 0) o[gid] = t[0]+t[64]+t[128]+t[192]; }\n";
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e = nil;
  id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e]; if (!lib) { NSLog(@"%@", e); return 1; }
  id<MTLCommandQueue> q = [d newCommandQueue];
  id<MTLComputePipelineState> (^P)(NSString*) = ^(NSString *n){ return [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:nil]; };
  double (^run)(id<MTLComputePipelineState>, NSArray*, uint32_t, MTLSize, MTLSize, int) = ^double(id<MTLComputePipelineState> p, NSArray *bufs, uint32_t n, MTLSize g, MTLSize t, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
      id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:p]; for (NSUInteger i = 0; i < bufs.count; i++) [en setBuffer:bufs[i] offset:0 atIndex:i];
      if (n) [en setBytes:&n length:4 atIndex:bufs.count];
      [en dispatchThreadgroups:g threadsPerThreadgroup:t]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
      double s = cb.GPUEndTime - cb.GPUStartTime; if (r > 0 && s < best) best = s; }
    return best; };
  size_t sizes[] = {1u<<20, 4u<<20, 8u<<20, 16u<<20, 32u<<20, 64u<<20, 256u<<20, 1024u<<20};
  id<MTLBuffer> out = [d newBufferWithLength:64<<20 options:MTLResourceStorageModeShared];
  for (int si = 0; si < 8; si++) { size_t sz = sizes[si];
    id<MTLBuffer> a = [d newBufferWithLength:sz options:MTLResourceStorageModeShared]; memset(a.contents, 1, sz);
    id<MTLBuffer> b = [d newBufferWithLength:sz options:MTLResourceStorageModeShared];
    uint32_t n = (uint32_t)(sz/16); double br = 1e9, bw = 1e9;
    for (int tg = 1024; tg <= 16384; tg *= 2) {
      double t = run(P(@"rd"), @[a,out], n, MTLSizeMake(tg,1,1), MTLSizeMake(256,1,1), sz > (64u<<20) ? 6 : 30); if (t < br) br = t;
      t = run(P(@"rdw"), @[a,b], n, MTLSizeMake(tg,1,1), MTLSizeMake(256,1,1), sz > (64u<<20) ? 6 : 30); if (t < bw) bw = t; }
    printf("buffer %5zu MiB: read %6.1f GB/s   copy(read+write) %6.1f GB/s  (%.1f us read)\n", sz>>20, sz/br/1e9, 2*sz/bw/1e9, br*1e6); }
  int ng = 20*64*4; // threadgroups
  double t = run(P(@"fma32"), @[out], 0, MTLSizeMake(ng,1,1), MTLSizeMake(256,1,1), 5);
  printf("fp32 FMA: %.2f TFLOPS\n", (double)ng*256*4096*4*4*2/t/1e12);
  t = run(P(@"fma16"), @[out], 0, MTLSizeMake(ng,1,1), MTLSizeMake(256,1,1), 5);
  printf("fp16 FMA: %.2f TFLOPS\n", (double)ng*256*4096*4*4*2/t/1e12);
  int nm = 20*256; t = run(P(@"mma16"), @[out], 0, MTLSizeMake(nm,1,1), MTLSizeMake(32,1,1), 5);
  printf("simdgroup 8x8 half MMA: %.2f TFLOPS\n", (double)nm*2048*4*512*2/t/1e12);
}}
