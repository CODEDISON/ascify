# Ascify

**Translate CUDA C/C++ source for Ascend.**

English · [简体中文](README.zh-CN.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

Ascify uses Clang to analyze CUDA source and rewrite supported APIs and kernel
constructs to Ascify compatibility headers and Ascend ACL interfaces. The
`ascify-clang` executable produces source that you compile, link, and validate
with your Ascend target toolchain.

```text
CUDA source  →  ascify-clang  →  Ascend-compatible source  →  CANN build and device tests
```

## What it supports

- **Source migration:** CUDA runtime and device constructs within the documented
  compatibility surface, with conversion statistics and optional JSON receipts.
- **Local headers:** Optional recursive conversion with checked dependency
  provenance and transactional output publication.
- **Ascend execution paths:** A general SIMT compatibility path and an explicit
  SIMD+SIMT Hybrid path for recognized row-wise Softmax, RMSNorm, and LayerNorm.
- **Conservative boundaries:** Unsupported patterns retain their original source
  or fail explicitly, according to the relevant conversion contract.

See the [compatibility reference](docs/compatibility.md) for supported CUDA APIs and device constructs.

## CUDA Samples on Ascend950DT

On 30 November 2026 (UTC), building on the 24 November single-install baseline
(38/38 translated, 29/38 passing 4/4), this update closed all **9** previous
build/device failures and eliminated duplicate device-global linking across the
**5** multi-TU samples. On Ascend950DT (CANN 9.1.0), all **9 fixed samples + 5
plain multi-TU links + 6 v13.0 regression controls + v13.4 `localityDomains`**
(21 programs total) passed conversion, target build, and four consecutive runs
(**84/84**). Together with the 18 unchanged v13.0 samples validated 4/4 on
24 November, all **38/38** CUDA Samples v13.0 vector samples (20 compute, 18
runtime, including the `clock` demonstration) now pass end-to-end.

| v13.0 result | CUDA Samples | Build or device check |
|---|---|---|
| 4/4 · compute | `binaryPartitionCG`, `cdpSimpleQuicksort`, `fp16ScalarProduct`, `reductionMultiBlockCG`, `scalarProd`, `simpleAWBarrier`, `simpleCooperativeGroups`, `simpleTemplates`, `simpleVoteIntrinsics`, `template`, `threadFenceReduction`, `vectorAdd`, `warpAggregatedAtomicsCG` | Compiled and linked the translated sample. `simpleCooperativeGroups` uses native CANN 9.1 SIMT `printf` and prints `2016` and four `120` sums. |
| 4/4 · plain multi-TU | `histogram`, `mergeSort`, `reduction`, `scan`, `sortingNetworks` | Ordinary separate `.o` compilation and linking after removing duplicate `asc_grid_barrier_*` definitions (no TU merge or shared-library workaround). |
| 4/4 · runtime | `cudaCompressibleMemory`, `graphMemoryNodes`, `simpleCallback`, `simpleCudaGraphs`, `simpleMultiCopy`, `simpleMultiGPU`, `simpleOccupancy`, `simpleP2P`, `simpleStreams`, `simpleZeroCopy`, `streamOrderedAllocation`, `streamOrderedAllocationP2P` | Compiled and linked the translated sample (`cudaCompressibleMemory` uses its audited two-root assembly; Graphs replay sequentially; cross-device P2P/events synchronize on host). |
| 4/4 · runtime (env) | `asyncAPI`, `cudaOpenMP`, `simpleMPI` | `asyncAPI` used the profiling library and a writable `ASCIFY_PROFILE_DIR`. OpenMP used one visible device. MPI used two processes on one host. |
| 4/4 · standalone build | `shfl_scan` | Used `--standalone-device-executable` for the scan and integral-image checks. |
| 4/4 · demonstration | `clock` | The program ran and reported zero cycles. It has no numerical assertion. |
| 4/4 · Driver adapter | `simpleDrvRuntime`, `vectorAddDrv`, `vectorAddMMAP` | Ordinary separate `.o` compilation and linking; requires static typed kernel-launch registration and forwarding headers (`vectorAddMMAP` passes two-device VMM check and vector-add tolerance). |

The tested v13.0 CUDA Samples revision was `3f1c5096` (21 programs re-verified
on this clean installation; the other 18 unchanged v13.0 samples retain their
24 November 4/4 results on the same DT platform). Outside this 38-sample set,
both CUDA source files for `cdpAdvancedQuicksort` translated, and the target
compiler rejected an inline type.

| CUDA Samples v13.4 (revision `5443602d`) | Result |
|---|---|
| `localityDomains` | Built and ran four times (4/4). The stream and allocation both reported domain 0. The program reported 64 SMs per domain and a split resource with `smCount = 0`. |
| `localityDomainsDrv` | Host C++ translation succeeded. Undeclared Driver types and a missing compatibility namespace stopped target compilation. |

### Known Limitations (DT & Emulation Boundaries)

- **Driver binary loading:** No source-free `.ptx` / `.cubin` loading or JIT; Driver API targets require CUDA source with static typed kernel-launch registration.
- **Dynamic Parallelism (CDP):** Emulated via a fixed-capacity device task queue drained/replayed on host `cudaDeviceSynchronize`; does not support in-kernel blocking parent-child readback, unbounded dynamic fan-out, or fine-grained device child-stream dependencies.
- **Cross-device P2P & async pools:** Same-device streams keep native ordering; because CANN 9.1 native cross-device event edges do not advance, cross-device event waits and memory sync fall back to host coordination (no pure device-side cross-device atomics or page-fault UVM migration).
- **VMM / compressible memory / locality domains:** Mapped through compatibility-layer ledgers for functional semantics, without hardware zero-copy page-table remapping, lossless compression bandwidth gains, or physical multi-domain SM partitioning.
- **CUDA Graphs:** User-space topological replay with parameter snapshots for functional compatibility; does not provide driver/hardware whole-graph launch-latency reduction or device-side graph updates.
- **On-chip coordination & static-proof boundaries:** `grid_group::sync` uses GM atomics and requires all launched blocks to remain co-resident (enforced via occupancy clamping); `clock` currently returns placeholder `0`; unprovable kernel handles, thread bounds, or macro branches fail closed; graphics interop, hardware texture filtering, and Tensor Core MMA are outside the Vector translation scope.

## Quick start

You need CMake 3.16.8+, a C++17 compiler, Ninja, matching LLVM/Clang development
files, and a CUDA Toolkit directory for parsing. Conversion does not require a
GPU or NPU. Python 3.9+ is required for repository checks and test tooling.

```bash
git clone https://github.com/CODEDISON/ascify.git
cd ascify

export LLVM_BUILD_DIR=/path/to/llvm
./build.sh
cmake --install build
```

`LLVM_BUILD_DIR` may be an LLVM development installation or build tree containing
both `LLVMConfig.cmake` and `ClangConfig.cmake`. For a checkout, you can instead set
`LLVM_PROJECT_PATH=/path/to/llvm-project` to use its `build/` directory.

Convert the included FP32 vector-add example:

```bash
mkdir -p .work/examples

ascify_install/bin/ascify-clang examples/vector_add.cu \
  --cuda-path=/path/to/cuda \
  --target-policy=dav-c310-vec \
  --migration-receipt="$PWD/.work/examples/vector_add.receipt.json" \
  -o "$PWD/.work/examples/vector_add.cu.dpp" \
  -- -std=c++17
```

The installed executable locates its private Clang parsing resources in
`libexec/ascify/clang/<major>/`. Custom layouts can pass
`--clang-resource-directory=/path/to/clang/resource`. Internal
`CUDA2DPP` filenames and the `.dpp` output suffix are retained Ascend compatibility
names. The [English guide](docs/user-guide.en.md) and
[中文使用手册](docs/user-guide.zh-CN.md) cover dependency setup, result checks,
target compilation, and troubleshooting.

## Conversion modes

| Mode | Selection | Scope |
|---|---|---|
| Conservative defaults | `--target-policy=portable --simt-math=precise` | Default source conversion policy |
| Target SIMT | `--target-policy=dav-c310-vec` | Target-specific compatibility and guarded rewrites |
| SIMD+SIMT Hybrid | Add `--simt-math=fast --target-recipe=dav-3510-rowwise-simd-v1` to target SIMT | Explicit, proved row-wise recipes with whole-operator SIMT fallback on selector misses |

Hybrid output needs the separately built runtime in
`runtime/dav_3510/rowwise/`. Start with the
[row-wise conversion guide](docs/rowwise-simd-conversion.md) for supported
shapes, ABI requirements, and target validation.

On 950PR, the updated OneFlow FP16 Softmax build (`392330b`) passed all
1,000 frozen accuracy cases. Against the frozen A800 reference, its two full
1,000-case timing runs scored **47.86% and 47.70%**, below the original
build's 56.04% in the same November campaign and the 80% target. Summed ACL
event time over 20,000 dispatches fell from 567.56 s to 316.01 s and 346.30 s.
The score weights each case equally. The original build scored 92.17% in
September and 44.40% and 45.13% in the initial November rechecks.

RMSNorm plain and affine reached 81.53% and 80.86% in the November
reproduction. Those 950PR timing benchmarks used OneFlow target headers
regenerated with `610b517`; this update restored template and macro-expanded
occupancy proofs (`softmax.cuh`, `layer_norm.cuh`, and `rms_norm.cuh` now emit
**3 / 1 / 3** Hybrid SIMD dispatches with same-wrapper SIMT fallbacks and
compile with CCEC `rc=0`, while `rmsnorm_affine_store.cuh` keeps its zero-dispatch
contract). See the [conversion and performance results](docs/validation-matrix.md#oneflow-fp16-hybrid-on-950pr).

## Documentation

| Task | Guide |
|---|---|
| Install and convert your first source | [English](docs/user-guide.en.md) · [中文](docs/user-guide.zh-CN.md) |
| Look up CLI options and conversion boundaries | [Source conversion reference](docs/conversion-reference.md) |
| Understand the implementation and supported APIs | [Architecture](docs/architecture.md) · [Compatibility](docs/compatibility.md) |
| Add a capability or fix a bug | [Contributing](CONTRIBUTING.md) |
| Prepare a release | [Release process](docs/release-process.md) |

## Development

```bash
python3 tools/check_repository.py --root .
ASCIFY_BINARY= sh tests/run_release_checks.sh
```

The host suite checks repository and semantic contracts. Native build, installed
CLI, actual CUDA conversion, and device checks have separate scopes; see
[Contributing](CONTRIBUTING.md) for the commands and required evidence.

| Directory | Responsibility |
|---|---|
| `src/` | Clang analysis, rewrite rules, CLI, and statistics |
| `include/ascify/`, `acl_cub/` | Public compatibility headers consumed by generated Ascend source |
| `frontend_compat/` | Versioned profiles used when parsing CUDA input |
| `runtime/` | Device implementations linked by generated Hybrid code |
| `tests/`, `examples/` | Fixed fixtures, checks, and CUDA examples |
| `docs/`, `tools/` | Documentation and development tools |

For example, a converted `cudaMalloc` call uses `ascify::cudaMalloc` from
`<ascify/ascify_cuda_compat.hpp>`. The `ascify/` prefix names the public header
namespace; compile generated code with `-I<install-prefix>/include`. The
translator implementation itself lives in `src/`. Its private Clang parsing
headers are installed under `libexec/ascify/clang/<major>/include`, separate from
the public compatibility headers.

## License and attribution

See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Individual file notices retain their terms, including inherited MIT-licensed
translator code and third-party CUDA fixtures. Copyright and source attribution
are preserved in the repository and installed notices.
