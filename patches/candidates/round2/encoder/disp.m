// dispatch / barrier / command-buffer cost model microbenchmark (M4 Pro)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mach/mach_time.h>
static NSString *src = @
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void tiny(device float *o [[buffer(0)]], constant uint &k [[buffer(1)]], uint t [[thread_position_in_grid]]) {"
"  o[k*32 + t] = o[k*32 + t] + 1.0f; }\n"
"kernel void tiny2(device float *o [[buffer(0)]], constant uint &k [[buffer(1)]], uint t [[thread_position_in_grid]]) {"
"  o[k*32 + t] = o[k*32 + t] * 1.0001f; }\n"
"struct A { uint k; uint pad[15]; };\n"
"kernel void tinyb(device float *o [[buffer(0)]], constant A &a [[buffer(1)]], uint t [[thread_position_in_grid]]) {"
"  o[a.k*32 + t] = o[a.k*32 + t] + 1.0f; }\n"
// bandwidth-ish kernel: each of ntg threadgroups reads `per` float4 and writes one float
"kernel void mid(device const float4 *a [[buffer(0)]], device float *o [[buffer(1)]], constant uint &per [[buffer(2)]],"
"  uint tg [[threadgroup_position_in_grid]], uint l [[thread_position_in_threadgroup]]) {"
"  float4 s = 0; for (uint i = l; i < per; i += 256) s += a[tg*per + i]; if (s.x == 1234.5f) o[tg] = s.y; }\n";

static id<MTLDevice> d; static id<MTLCommandQueue> q;
static id<MTLComputePipelineState> P(id<MTLLibrary> lib, NSString *n) { return [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:nil]; }
static double now(void) { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return (double) mach_absolute_time()*tb.numer/tb.denom*1e-9; }

typedef void (^Enc)(id<MTLComputeCommandEncoder> en, int i);

// returns per-dispatch GPU time (us), median over reps; also CPU encode per dispatch
static void bench(const char *name, int N, int ncb, MTLDispatchType dt, Enc body) {
  double g[9], c[9], w[9];
  for (int r = 0; r < 9; r++) {
    double t0 = now(); NSMutableArray *cbs = [NSMutableArray array];
    int per = (N + ncb - 1)/ncb; double tenc = 0;
    for (int b = 0; b < ncb; b++) {
      double e0 = now();
      id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:dt];
      for (int i = b*per; i < MIN(N, (b+1)*per); i++) body(en, i);
      [en endEncoding]; tenc += now() - e0; [cb commit]; [cbs addObject:cb]; }
    [[cbs lastObject] waitUntilCompleted]; double t1 = now();
    double gs = [cbs[0] GPUStartTime], ge = [[cbs lastObject] GPUEndTime];
    g[r] = (ge - gs)/N*1e6; c[r] = tenc/N*1e6; w[r] = (t1 - t0)/N*1e6; }
  // sort g
  for (int i = 0; i < 9; i++) for (int j = i+1; j < 9; j++) { if (g[j] < g[i]) { double t = g[i]; g[i] = g[j]; g[j] = t; } if (c[j] < c[i]) { double t = c[i]; c[i] = c[j]; c[j] = t; } if (w[j] < w[i]) { double t = w[i]; w[i] = w[j]; w[j] = t; } }
  printf("%-58s gpu %6.3f us/disp  cpu-enc %5.3f  wall %6.3f\n", name, g[4], c[4], w[4]);
}

int main(int argc, char **argv) { @autoreleasepool {
  d = MTLCreateSystemDefaultDevice(); NSError *e = nil;
  id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e]; if (!lib) { NSLog(@"%@", e); return 1; }
  q = [d newCommandQueue];
  id<MTLComputePipelineState> pt = P(lib, @"tiny"), pt2 = P(lib, @"tiny2"), ptb = P(lib, @"tinyb"), pm = P(lib, @"mid");
  id<MTLBuffer> o = [d newBufferWithLength:64<<20 options:MTLResourceStorageModeShared];
  id<MTLBuffer> o2 = [d newBufferWithLength:64<<20 options:MTLResourceStorageModeShared];
  id<MTLBuffer> big = [d newBufferWithLength:256<<20 options:MTLResourceStorageModeShared]; memset(big.contents, 1, 256<<20);
  id<MTLBuffer> args = [d newBufferWithLength:4096*64 options:MTLResourceStorageModeShared];
  for (int i = 0; i < 4096; i++) ((uint32_t*)args.contents)[i*16] = i % 1024;
  const int N = 2000;
  MTLSize g1 = MTLSizeMake(1,1,1), t32 = MTLSizeMake(32,1,1);
  MTLDispatchType C = MTLDispatchTypeConcurrent, S = MTLDispatchTypeSerial;

  printf("== tiny kernels (1 TG x 32 thr), N=%d\n", N);
  bench("concurrent, no barrier (independent)", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = i%1024; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; });
  bench("concurrent, barrier(scope buffers) every dispatch", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  bench("concurrent, barrier(resources:[o]) every dispatch", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; id<MTLResource> rs[1] = {o}; [en memoryBarrierWithResources:rs count:1]; });
  bench("serial encoder (implicit barriers)", N, 1, S, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; });
  for (int every = 2; every <= 16; every *= 2) {
    char nm[128]; snprintf(nm, sizeof nm, "concurrent, barrier every %d dispatches", every);
    bench(nm, N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
      [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = i%1024; [en setBytes:&k length:4 atIndex:1];
      [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; if (i % every == every-1) [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }); }
  bench("barrier each, PSO alternates tiny/tiny2", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:(i&1) ? pt2 : pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  bench("barrier each, no redundant set calls (PSO+buf once)", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    if (i == 0) { [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; }
    uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  bench("barrier each, args via setBuffer offset (64B struct)", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:ptb]; [en setBuffer:o offset:0 atIndex:0]; [en setBuffer:args offset:0 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  bench("barrier each, args via setBytes (64B struct)", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    uint32_t a[16] = {0}; [en setComputePipelineState:ptb]; [en setBuffer:o offset:0 atIndex:0]; [en setBytes:a length:64 atIndex:1];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  bench("barrier each, 6 buffers bound per dispatch", N, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
    [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
    for (int j = 2; j < 7; j++) [en setBuffer:o2 offset:j*256 atIndex:j];
    [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
  for (int ncb = 1; ncb <= 128; ncb *= 4) {
    char nm[128]; snprintf(nm, sizeof nm, "barrier each, split over %d command buffers", ncb);
    bench(nm, N, ncb, C, ^(id<MTLComputeCommandEncoder> en, int i) {
      [en setComputePipelineState:pt]; [en setBuffer:o offset:0 atIndex:0]; uint32_t k = 0; [en setBytes:&k length:4 atIndex:1];
      [en dispatchThreadgroups:g1 threadsPerThreadgroup:t32]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }); }

  // mid-size kernels: reading a 256 MB buffer in N pieces (each dispatch different region => DRAM bound)
  printf("== bandwidth kernels: N dispatches, each reads S KiB from a 256 MiB buffer (DRAM)\n");
  int sizes_kb[] = {16, 64, 256, 1024};
  for (int si = 0; si < 4; si++) for (int ntgsel = 0; ntgsel < 2; ntgsel++) {
    int kb = sizes_kb[si]; int ntg = ntgsel ? 256 : 32; uint32_t per = kb*1024/16/ntg; int n = MIN(N, (256<<10)/kb);
    for (int mode = 0; mode < 3; mode++) {
      char nm[160]; snprintf(nm, sizeof nm, "%4d KiB, %3d TG: %s (n=%d)", kb, ntg, mode == 0 ? "no barrier" : mode == 1 ? "barrier each" : "barrier every 4", n);
      bench(nm, n, 1, C, ^(id<MTLComputeCommandEncoder> en, int i) {
        [en setComputePipelineState:pm]; [en setBuffer:big offset:(size_t)i*kb*1024 atIndex:0]; [en setBuffer:o offset:(i%1024)*1024 atIndex:1];
        [en setBytes:&per length:4 atIndex:2];
        [en dispatchThreadgroups:MTLSizeMake(ntg,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        if (mode == 1 || (mode == 2 && i % 4 == 3)) [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }); }
  }
}}
