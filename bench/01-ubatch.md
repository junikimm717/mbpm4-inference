| model                          |       size |     params | backend    | threads | n_batch | n_ubatch |  fa | lazy_mode  |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ------: | -------: | --: | ---------- | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |    4096 |      256 |   1 | on         |          pp4096 |        564.84 ± 0.69 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |    4096 |      512 |   1 | on         |          pp4096 |        630.08 ± 1.35 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |    4096 |     1024 |   1 | on         |          pp4096 |        638.00 ± 0.11 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |    4096 |     2048 |   1 | on         |          pp4096 |        588.43 ± 5.68 |
| qwen4exp 35B.A3B IQ2_XS - 2.3125 bpw |  22.56 GiB |    56.38 B | MTL,BLAS   |      10 |    4096 |     4096 |   1 | on         |          pp4096 |        457.86 ± 4.86 |

build: e922afc (1)
