| model                          |       size |     params | backend    | threads | n_ubatch | type_k | type_v |  fa | lazy_mode  |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | -------: | -----: | -----: | --: | ---------- | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         |          pp1024 |        627.01 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         |            tg64 |         49.08 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         | pp1024 @ d32768 |        521.84 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         |   tg64 @ d32768 |         41.48 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         | pp1024 @ d98304 |        443.92 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |    f16 |   1 | on         |   tg64 @ d98304 |         37.21 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         |          pp1024 |        583.12 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         |            tg64 |         45.69 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         | pp1024 @ d32768 |        121.20 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         |   tg64 @ d32768 |         19.44 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         | pp1024 @ d98304 |         56.63 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |    f16 |   q8_0 |   1 | on         |   tg64 @ d98304 |         15.12 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |   q8_0 |    f16 |   1 | on         |          pp1024 |        583.92 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |   q8_0 |    f16 |   1 | on         |            tg64 |         45.91 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |   q8_0 |    f16 |   1 | on         | pp1024 @ d32768 |        123.08 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |     1024 |   q8_0 |    f16 |   1 | on         |   tg64 @ d32768 |         23.10 ± 0.00 |
