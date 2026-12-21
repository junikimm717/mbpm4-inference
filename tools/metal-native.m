// metal-native: build one specialized compute pipeline on the local GPU exactly like ggml-metal does at runtime
// (newLibraryWithSource + MTLFunctionConstantValues), print its pipeline stats and serialize the native code into an
// MTLBinaryArchive (mach-o, AppleGPU slice). Used by tools/metal-asm.sh; see tools/REVIEW-GUIDE.md.
//
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation tools/metal-native.m -o <out>/metal-native
// Usage: metal-native (--source file.metal | --metallib file.metallib) --function <name>
//                     [--fc idx:type:value ...] [--define NAME=VALUE ...] [--no-ggml-defines] [--archive out.bin]
//   type: bool | short | int16 | ushort | uint16 | int | int32 | uint | uint32 | float | half
//                     [--max-threads N] [--remarks]
//   ggml defines (default on, same as the embedded-library runtime on M4): GGML_METAL_HAS_BF16=1, GGML_METAL_EMBED_LIBRARY=1
//   Compiler statistics come from the driver's (undocumented) pipeline option bit 18, the same data Xcode's shader
//   profiler shows: instruction count and mix, device/threadgroup load/store counts, temporary/uniform register
//   counts, spilled bytes, and LLVM remarks (regalloc spills/reloads, stack bytes). Read-only; codegen is unchanged.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <getopt.h>

static void die(NSError * err, const char * what) {
    fprintf(stderr, "metal-native: %s: %s\n", what, err ? [[err description] UTF8String] : "(no error info)");
    exit(1);
}

static void set_fc(MTLFunctionConstantValues * cv, const char * spec) {
    char type[32]; long idx; char val[64];
    if (sscanf(spec, "%ld:%31[^:]:%63s", &idx, type, val) != 3) { fprintf(stderr, "bad --fc %s (want idx:type:value)\n", spec); exit(1); }
    NSUInteger i = (NSUInteger) idx;
    if (!strcmp(type, "bool")) {
        bool v = !strcmp(val, "true") || !strcmp(val, "1");
        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:i];
    } else if (!strcmp(type, "short") || !strcmp(type, "int16")) {
        int16_t v = (int16_t) strtol(val, NULL, 0); [cv setConstantValue:&v type:MTLDataTypeShort atIndex:i];
    } else if (!strcmp(type, "ushort") || !strcmp(type, "uint16")) {
        uint16_t v = (uint16_t) strtoul(val, NULL, 0); [cv setConstantValue:&v type:MTLDataTypeUShort atIndex:i];
    } else if (!strcmp(type, "int") || !strcmp(type, "int32")) {
        int32_t v = (int32_t) strtol(val, NULL, 0); [cv setConstantValue:&v type:MTLDataTypeInt atIndex:i];
    } else if (!strcmp(type, "uint") || !strcmp(type, "uint32")) {
        uint32_t v = (uint32_t) strtoul(val, NULL, 0); [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:i];
    } else if (!strcmp(type, "float")) {
        float v = strtof(val, NULL); [cv setConstantValue:&v type:MTLDataTypeFloat atIndex:i];
    } else if (!strcmp(type, "half")) {
        __fp16 v = (__fp16) strtof(val, NULL); [cv setConstantValue:&v type:MTLDataTypeHalf atIndex:i];
    } else { fprintf(stderr, "unknown fc type %s\n", type); exit(1); }
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        const char * src = NULL, * mlib = NULL, * fn = NULL, * arch_out = NULL;
        bool ggml_defines = true, remarks = false;
        long max_threads = 0;
        NSMutableArray<NSString *> * fcs = [NSMutableArray array];
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];
        static const struct option lo[] = {
            {"source", 1, 0, 's'}, {"metallib", 1, 0, 'l'}, {"function", 1, 0, 'f'}, {"fc", 1, 0, 'c'},
            {"define", 1, 0, 'D'}, {"archive", 1, 0, 'o'}, {"no-ggml-defines", 0, 0, 'n'},
            {"max-threads", 1, 0, 't'}, {"remarks", 0, 0, 'r'}, {0, 0, 0, 0}};
        int c;
        while ((c = getopt_long(argc, argv, "s:l:f:c:D:o:nt:r", lo, NULL)) > 0) {
            switch (c) {
                case 's': src = optarg; break;
                case 'l': mlib = optarg; break;
                case 'f': fn = optarg; break;
                case 'c': [fcs addObject:@(optarg)]; break;
                case 'D': {
                    NSString * d = @(optarg); NSRange r = [d rangeOfString:@"="];
                    if (r.location == NSNotFound) prep[d] = @"1";
                    else prep[[d substringToIndex:r.location]] = [d substringFromIndex:r.location + 1];
                } break;
                case 'o': arch_out = optarg; break;
                case 'n': ggml_defines = false; break;
                case 't': max_threads = strtol(optarg, NULL, 0); break;
                case 'r': remarks = true; break;
                default: fprintf(stderr, "see header of tools/metal-native.m for usage\n"); return 1;
            }
        }
        if ((!src && !mlib) || !fn) { fprintf(stderr, "need --source/--metallib and --function\n"); return 1; }
        if (ggml_defines) {
            if (!prep[@"GGML_METAL_HAS_BF16"])        prep[@"GGML_METAL_HAS_BF16"] = @"1";
            if (!prep[@"GGML_METAL_EMBED_LIBRARY"])   prep[@"GGML_METAL_EMBED_LIBRARY"] = @"1";
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        NSError * err = nil;
        id<MTLLibrary> lib;
        if (src) {
            NSString * s = [NSString stringWithContentsOfFile:@(src) encoding:NSUTF8StringEncoding error:&err];
            if (!s) die(err, "read source");
            MTLCompileOptions * opt = [MTLCompileOptions new]; // ggml-metal uses the defaults (fast math on)
            opt.preprocessorMacros = prep;
            lib = [dev newLibraryWithSource:s options:opt error:&err];
        } else {
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(mlib)] error:&err];
        }
        if (!lib) die(err, "library");

        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        for (NSString * s in fcs) set_fc(cv, [s UTF8String]);
        id<MTLFunction> f = [lib newFunctionWithName:@(fn) constantValues:cv error:&err];
        if (!f) die(err, "function (missing function constant? pass --fc idx:type:value)");

        MTLComputePipelineDescriptor * desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = f;
        if (max_threads > 0) desc.maxTotalThreadsPerThreadgroup = (NSUInteger) max_threads;
        MTLComputePipelineReflection * refl = nil;
        const MTLPipelineOption opt_stats = (MTLPipelineOption) (1ull << 18); // private: performance statistics
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithDescriptor:desc options:opt_stats
                                                                        reflection:&refl error:&err];
        if (!ps) die(err, "pipeline");
        printf("device                         %s\n", [[dev name] UTF8String]);
        printf("function                       %s\n", fn);
        printf("maxTotalThreadsPerThreadgroup  %lu\n", (unsigned long) ps.maxTotalThreadsPerThreadgroup);
        printf("threadExecutionWidth           %lu\n", (unsigned long) ps.threadExecutionWidth);
        printf("staticThreadgroupMemoryLength  %lu\n", (unsigned long) ps.staticThreadgroupMemoryLength);
        NSDictionary * st = nil;
        if ([refl respondsToSelector:NSSelectorFromString(@"performanceStatistics")]) {
            st = [(id) refl valueForKey:@"performanceStatistics"];
        }
        if ([st isKindOfClass:[NSDictionary class]]) {
            for (NSString * k in [[st allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
                id v = st[k];
                if ([k isEqualToString:@"Remarks"] || [v isKindOfClass:[NSDictionary class]]) continue;
                if ([v isKindOfClass:[NSArray class]]) v = [(NSArray *) v componentsJoinedByString:@", "];
                printf("stat: %-40s %s\n", [k UTF8String], [[v description] UTF8String]);
            }
            NSString * rm = st[@"Remarks"];
            if ([rm isKindOfClass:[NSString class]]) {
                // condense the YAML remarks: one line per remark with its numeric args
                for (NSString * doc in [rm componentsSeparatedByString:@"--- "]) {
                    if (![doc length]) continue;
                    NSMutableString * line = [NSMutableString string];
                    for (NSString * l in [doc componentsSeparatedByString:@"\n"]) {
                        NSString * t = [l stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                        if ([t hasPrefix:@"!"] || [t hasPrefix:@"Pass:"] || [t hasPrefix:@"Name:"] || [t hasPrefix:@"Function:"] ||
                            ([t hasPrefix:@"- Num"] ) || [t hasPrefix:@"- Total"]) {
                            [line appendFormat:@"%@ ", t];
                        }
                    }
                    if (remarks || ([line rangeOfString:@"InstructionMix"].location == NSNotFound &&
                                    [line rangeOfString:@"Name:            AlwaysInline"].location == NSNotFound)) {
                        printf("remark: %s\n", [line UTF8String]);
                    }
                }
                // per basic block instruction counts of agc.main (the asm-printer InstructionMix remarks):
                // loop bodies are the for.body* / while.body* blocks
                for (NSString * doc in [rm componentsSeparatedByString:@"--- "]) {
                    if ([doc rangeOfString:@"InstructionMix"].location == NSNotFound) continue;
                    if ([doc rangeOfString:@"Function:        agc.main\n"].location == NSNotFound) continue;
                    NSString * bb = nil, * n = nil;
                    for (NSString * l in [doc componentsSeparatedByString:@"\n"]) {
                        NSString * t = [l stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                        if ([t hasPrefix:@"- BasicBlock:"]) bb = [[t substringFromIndex:13] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                        if ([t hasPrefix:@"- INST_:"])      n  = [[t substringFromIndex:8]  stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                    }
                    if (bb && n) {
                        if ([bb length] > 60) bb = [[bb substringToIndex:60] stringByAppendingString:@"..."];
                        printf("bb: %-64s %s\n", [bb UTF8String], [[n stringByReplacingOccurrencesOfString:@"'" withString:@""] UTF8String]);
                    }
                }
                if (remarks) printf("%s\n", [rm UTF8String]);
            }
        } else {
            printf("stat: (driver returned no performance statistics)\n");
        }

        if (arch_out) {
            id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
            if (!ar) die(err, "binary archive");
            if (![ar addComputePipelineFunctionsWithDescriptor:desc error:&err]) die(err, "archive add");
            if (![ar serializeToURL:[NSURL fileURLWithPath:@(arch_out)] error:&err]) die(err, "archive serialize");
            printf("archive                        %s\n", arch_out);
        }
    }
    return 0;
}
