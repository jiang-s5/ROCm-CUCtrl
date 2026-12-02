# Third-party components

ROCm-CUCtrl's own code is MIT (LICENSE). It links against, modifies or was tested with the
following third-party components. The llama.cpp patch includes upstream context lines.
The full dependencies and model weights are external.

| Component | Used how | License (as published by the project) | Notes |
|---|---|---|---|
| **ROCm / HIP runtime** (`libamdhip64.so`, headers `hip/hip_runtime_api.h`) | linked at runtime by `libcuctrl.so` and the HIP targets | MIT / Apache-2.0 with LLVM exception (ROCm packaging) | API used: `hipExtStreamCreateWithCUMask`, `hipExtStreamGetCUMask`, stream/event/sync calls; environment variable `ROC_GLOBAL_CU_MASK` observed in the runtime binary (undocumented) |
| **ROCm clang / hipcc** | host + device compiler for HIP targets | Apache-2.0 with LLVM exception | build-time only |
| **llama.cpp** `ggml/src/ggml-cuda/common.cuh` @ `311d4211` | `adapters/llama.cpp/cuctrl_adapter.patch` modifies this file; the patched server is a build prerequisite of `examples/dual_llm/run_dual.py` | MIT, Copyright (c) 2023-2026 The ggml authors | see [the upstream license](adapters/llama.cpp/LICENSE); apply the patch to a clean copy |
| **Qwen3-0.6B** GGUF | model used in the llama.cpp integration test | Apache-2.0 (model weights) | not included; pass `--model` |
| **ECLIP** (arXiv 2506.12598), **libsmctrl** (maestro-project) | cited; ideas compared in `research/RELATED_PROJECTS.md` | – | no code reused |

If you redistribute binaries built from this repository, make sure your distribution
complies with the licenses of ROCm and, for the llama.cpp adapter, of llama.cpp.
