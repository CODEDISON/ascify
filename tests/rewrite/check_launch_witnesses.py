#!/usr/bin/env python3
"""Exercise launch-owner, packet and kernel-identity proofs with the configured SDK."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

binary = os.environ["ASCIFY_BINARY"]
sdk = Path(os.environ["ASCIFY_CUDA_PATH"])
resource = os.environ["ASCIFY_CLANG_RESOURCE_DIRECTORY"]


def translate(directory, name, source, *, recipe="none", positive=True, extra=()):
    src = directory / (name + ".cu")
    output = directory / (name + ".cce")
    src.write_text(source)
    command = [binary, str(src), "--input-language=cuda", "--cuda-gpu-arch=sm_75",
               "--target-policy=dav-c310-vec", "--target-recipe=" + recipe,
               "--simt-math=" + ("precise" if recipe == "none" else "fast"),
               "--default-preprocessor", "--frontend-compat=ascify-admitted-v1",
               "--cuda-path=" + str(sdk), "--clang-resource-directory=" + resource,
               *extra, "-o", str(output), "--", "-x", "cuda", "-std=c++17",
               "-fgpu-rdc", "-I" + str(sdk / "include/cccl")]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    assert (result.returncode == 0) == positive, result.stderr
    assert output.exists() == positive, (name, result.stderr)
    return output.read_text() if positive else result.stderr


with tempfile.TemporaryDirectory(prefix="ascify-launch-contracts-") as tmp:
    root = Path(tmp)
    graph = translate(root, "graph", """
#include <cuda_runtime.h>
__global__ void transform(int *value) { *value = 3; }
struct Other { void *func; };
void observe(void *);
void host(cudaKernelNodeParams &p, Other &other) {
  p.func = (void *)transform;
  cudaKernelNodeParams init{(void *)transform};
  other.func = (void *)transform;
  observe((void *)transform);
}
""")
    assert graph.count("(void *)&ascify_graphglue_transform") == 2, graph
    assert "other.func = (void *)transform" in graph and "observe((void *)transform)" in graph
    assert "ASCIFY_GLOBAL void transform(int *);" not in graph
    assert graph.index("transform(int *value)") < graph.index("transform<<<"), graph

    cdp = translate(root, "shapes", """
#include <cuda_runtime.h>
__global__ void leaf(int *out) { *out = 1; }
__global__ void parent(int *out, dim3 shape, unsigned n) {
  leaf<<<n,1>>>(out);
  leaf<<<dim3(n,2),dim3(3,4,5)>>>(out);
  leaf<<<shape,1>>>(out);
}
void launch(int *out) { parent<<<1,1>>>(out,dim3(4,3,2),1); }
""")
    assert re.search(r"enqueue<\d+>\(\(n\), 1u, 1u, \(1\), 1u, 1u", cdp), cdp
    assert re.search(r"enqueue<\d+>\(\(n\), \(2\), 1u, \(3\), \(4\), \(5\)", cdp), cdp
    assert "(shape).x, (shape).y, (shape).z" in cdp, cdp

    layout = translate(root, "layout", """
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void aligned(int *a, int *b, int *c, int lo, int hi) {
  auto group = cg::coalesced_threads();
  if (group.thread_rank() == 0) *c = *a + *b + lo + hi;
}
__global__ void interior(unsigned lo, int *out, unsigned hi) {
  auto group = cg::coalesced_threads();
  if (group.thread_rank() == 0) *out = lo + hi;
}
void launch(int *a, int *b, int *c) {
  aligned<<<1,32>>>(a,b,c,1,2);
  interior<<<1,32>>>(1,c,2);
}
""")
    assert layout.count(", unsigned int = 0u") == 1, layout
    assert "unsigned hi, unsigned int = 0u)" in layout and "int hi)" in layout

    leaf = root / "once.h"
    leaf.write_text("#pragma once\ninline int increment(int x = 1) { return x+1; }\n")
    outputs = []
    for name in ("left", "right"):
        translate(root, name, '#include "once.h"\nint ' + name + '() { return increment(); }\n',
                  extra=("--local-headers-recursive",))
        leaves = list((root / (name + ".cce.headers")).rglob("once.h.dpp"))
        assert len(leaves) == 1, leaves
        outputs.append(leaves[0])
    guards = [re.search(r"^#ifndef (ASCIFY_LOCAL_HEADER_ONCE_[0-9a-f]{64})$", h.read_text(),
                        re.MULTILINE) for h in outputs]
    assert all(guards) and guards[0][1] == guards[1][1]
    combined = root / "consume.cpp"
    combined.write_text("".join('#include "' + str(h) + '"\n' for h in outputs))
    subprocess.run([os.environ.get("CLANG", "clang++"), "-x", "c++", "-std=c++17",
                    "-fsyntax-only", str(combined)], check=True)

    prints = translate(root, "execution", r"""
#include <cstdio>
__global__ void printOnDevice(int *out) { *out = printf("device %d\n", 42); }
void host(int value) {
  [value] { printf("host %d\n", value); }();
}
""")
    assert prints.count("::ascify::devicePrintf(") == 1, prints
    assert 'printf("host %d' in prints and "device_printf.hpp" in prints

    template_query = """
#include <cuda_runtime.h>
template<class T> __global__ void __launch_bounds__(256) evaluate(T *out) { *out = T{}; }
#define QUERY(B, F) cudaOccupancyMaxActiveBlocksPerMultiprocessor(B, F, 32, 0)
template<class T> int inspect(int *blocks) { return QUERY(blocks, evaluate<T>); }
"""
    bound = translate(root, "template_bound", template_query, recipe="dav-3510-rowwise-simd-v1")
    assert "::ascify::cudaOccupancyMaxActiveBlocksPerMultiprocessorMaxThreads<256>" in bound
    assert bound.count("__launch_bounds__(256)") == 1
    observed = translate(root, "observed_macro", template_query.replace("32, 0)", "32, 0) + sizeof(#F)"),
                         recipe="dav-3510-rowwise-simd-v1", positive=False)
    assert "occupancy kernel-bound boundary" in observed

    unproved = translate(root, "unchecked", """
#include <cuda_runtime.h>
template<class F> int query(F any) {
  int count;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,any,32,0);
}
""", recipe="dav-3510-rowwise-simd-v1", positive=False)
    assert "occupancy kernel-bound boundary" in unproved, unproved

    versioned = translate(root, "version", """
#include <cuda_runtime_api.h>
#if CUDART_VERSION >= 10000
int runtime_epoch = CUDART_VERSION;
#endif
""")
    version = re.search(r"target CUDART_VERSION must equal the observed SDK version (\d+)", versioned)
    assert version, versioned
    stubs = Path(__file__).resolve().parent / "stubs"
    cpp = [os.environ.get("CLANG", "clang++"), "-x", "c++", "-E", "-I" + str(stubs),
           "-I" + str(Path(__file__).resolve().parents[2] / "include")]
    for expected, flags in ((True, ["-DCUDART_VERSION=" + version[1]]), (False, ["-DCUDART_VERSION=1"])):
        check = subprocess.run([*cpp, *flags, str(root / "version.cce")], capture_output=True, text=True)
        assert (check.returncode == 0) == expected, check.stderr
        if not expected:
            assert "target CUDART_VERSION must equal" in check.stderr, check.stderr

    module = translate(root, "module", """
extern "C" __global__ void scale(float *p, int n) { *p *= n; }
""", extra=("--driver-module",))
    assert "__device_stub__scale" in module and "::ascify::drv::registerKernel(" in module
    bad = translate(root, "module_cpp", "__global__ void hidden(int *p){ *p=1; }\n",
                    extra=("--driver-module",), positive=False)
    assert "driver module requires" in bad, bad
print("launch and kernel identity regressions passed")
