#!/usr/bin/env python3
"""Apply the ROCm-CUCtrl adapter to a CLEAN llama.cpp source tree (tested with commit
311d4211). Only ggml/src/ggml-cuda/common.cuh is touched (~45 lines). Every anchor
must match exactly once, otherwise nothing is written.

    python3 apply_adapter.py /path/to/llama.cpp [--check]

The adapter is inert unless the server is started with CUCTRL_SHIM=/path/libcuctrl_shim.so
(it dlopen()s the shim and attaches the per-device stream; no LD_PRELOAD, no CMake change).
"""
import argparse, os, shutil, sys

ANCHORS = {
    # 1) system include for dlopen/dlsym (Linux only)
    "#include <cstdio>\n":
        "#include <cstdio>\n"
        "#ifdef __linux__\n"
        "#include <cstdlib>\n"
        "#include <dlfcn.h>\n"
        "#endif\n",

    # 2) state: the managed stream slot + shim function pointers
    "    int curr_stream_no = 0;\n":
        "    int curr_stream_no = 0;\n"
        "\n"
        "#ifdef GGML_USE_HIP\n"
        "    // ---- ROCm-CUCtrl adapter (optional; inert unless libcuctrl_shim is loaded) ----\n"
        "    // Start the server with CUCTRL_SHIM=/path/to/libcuctrl_shim.so to enable. The CU-mask\n"
        "    // managed stream then replaces the stream returned by stream(); change masks with\n"
        "    //   cuctrl set --pid <server pid> --mask 0x3ff       (adapters/llama.cpp/README.md)\n"
        "    // llama.cpp creates several contexts per device (loading, inference, ...); each one\n"
        "    // attaches its own managed stream. The slot lives on the heap so the shim never\n"
        "    // writes through a dangling pointer, and the guard detaches when this context dies.\n"
        "    struct CuctrlGuard {\n"
        "        void ** slot = nullptr;\n"
        "        int  (*detach_fn)(void **) = nullptr;\n"
        "        ~CuctrlGuard() { if (slot) { if (detach_fn) detach_fn(slot); free(slot); } }\n"
        "    };\n"
        "    void **    cuctrl_slot       = nullptr;   // heap-allocated; holds the hipStream_t once attached\n"
        "    CuctrlGuard cuctrl_guard;\n"
        "    void *     cuctrl_lib        = nullptr;    // dlopen handle, deliberately never closed\n"
        "    int  (*cuctrl_attach_fn)(int, void **, int (*)(void *, void *, void *), void *, const void *) = nullptr;\n"
        "    int  (*cuctrl_safe_point_fn)(int) = nullptr;\n"
        "    int  (*cuctrl_detach_fn)(void **) = nullptr;\n"
        "    bool  cuctrl_tried       = false;\n"
        "#endif\n",

    # 3) commit callback + poll/attach, placed right after the destructor declaration
    "    ~ggml_backend_cuda_context();\n":
        "    ~ggml_backend_cuda_context();\n"
        "\n"
        "#ifdef GGML_USE_HIP\n"
        "    // Called by the shim after a replacement stream was created and verified: rebind\n"
        "    // this device's cuBLAS/hipBLAS handle. Returning non-zero would roll the switch back.\n"
        "    static int cuctrl_commit_cb(void * /*old_stream*/, void * new_stream, void * ud) {\n"
        "        auto * ctx = static_cast<ggml_backend_cuda_context *>(ud);\n"
        "        if (ctx->cublas_handles[ctx->device][ctx->curr_stream_no] != nullptr) {\n"
        "            CUBLAS_CHECK(cublasSetStream(ctx->cublas_handles[ctx->device][ctx->curr_stream_no], (cudaStream_t) new_stream));\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "\n"
        "    // Runs on the thread that submits GPU work for this device (stream() is called from\n"
        "    // there). Attach is attempted once; afterwards only the cheap safe-point call runs\n"
        "    // (one atomic load when no switch is pending).\n"
        "    void cuctrl_poll() {\n"
        "        if (!cuctrl_tried) {\n"
        "            cuctrl_tried = true;\n"
        "            const char * path = getenv(\"CUCTRL_SHIM\");\n"
        "            if (path && path[0]) {\n"
        "                cuctrl_lib = dlopen(path, RTLD_NOW | RTLD_GLOBAL);\n"
        "                if (cuctrl_lib) {\n"
        "                    *(void **) (&cuctrl_attach_fn)     = dlsym(cuctrl_lib, \"cuctrl_attach\");\n"
        "                    *(void **) (&cuctrl_safe_point_fn) = dlsym(cuctrl_lib, \"cuctrl_safe_point_dev\");\n"
        "                    *(void **) (&cuctrl_detach_fn)     = dlsym(cuctrl_lib, \"cuctrl_detach_slot\");\n"
        "                    if (cuctrl_attach_fn && cuctrl_safe_point_fn) {\n"
        "                        cuctrl_slot = (void **) malloc(sizeof(void *));\n"
        "                        *cuctrl_slot = nullptr;\n"
        "                        cuctrl_guard.slot = cuctrl_slot;\n"
        "                        cuctrl_guard.detach_fn = cuctrl_detach_fn;\n"
        "                        const int rc = cuctrl_attach_fn(device, cuctrl_slot, cuctrl_commit_cb, this, nullptr);\n"
        "                        GGML_LOG_INFO(\"%s: cuctrl dev=%d rc=%d (%s)\\n\", __func__, device, rc,\n"
        "                                      rc == 0 ? \"CU-mask managed stream active\" : \"CU-mask control disabled\");\n"
        "                    } else {\n"
        "                        GGML_LOG_WARN(\"%s: cuctrl: %s lacks cuctrl_attach/cuctrl_safe_point_dev\\n\", __func__, path);\n"
        "                    }\n"
        "                } else {\n"
        "                    GGML_LOG_WARN(\"%s: cuctrl: dlopen(%s) failed: %s\\n\", __func__, path, dlerror());\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (cuctrl_slot != nullptr && *cuctrl_slot != nullptr) {\n"
        "            cuctrl_safe_point_fn(device);   // safe execution boundary between GPU submissions\n"
        "        }\n"
        "    }\n"
        "#endif\n",

    # 4) stream(): poll at every stream fetch, return the managed stream when attached
    "    cudaStream_t stream() { return stream(device, curr_stream_no); }\n":
        "    cudaStream_t stream() {\n"
        "#ifdef GGML_USE_HIP\n"
        "        cuctrl_poll();\n"
        "        if (cuctrl_slot != nullptr && *cuctrl_slot != nullptr) {\n"
        "            return (cudaStream_t) *cuctrl_slot;\n"
        "        }\n"
        "#endif\n"
        "        return stream(device, curr_stream_no);\n"
        "    }\n",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_dir")
    ap.add_argument("--check", action="store_true", help="only verify anchors; do not write")
    a = ap.parse_args()
    path = os.path.join(a.llama_dir, "ggml", "src", "ggml-cuda", "common.cuh")
    src = open(path, encoding="utf-8").read()
    if "ROCm-CUCtrl adapter" in src:
        print("already patched:", path)
        return 0
    out = src
    for anchor, repl in ANCHORS.items():
        n = out.count(anchor)
        if n != 1:
            print("ERROR: anchor found %d times (expected 1): %r" % (n, anchor.strip()[:70]))
            return 2
        out = out.replace(anchor, repl)
    print("%s: %d anchors OK (%d -> %d lines)" % (path, len(ANCHORS), src.count("\n"), out.count("\n")))
    if a.check:
        return 0
    shutil.copyfile(path, path + ".cuctrl_orig")
    open(path, "w", encoding="utf-8").write(out)
    print("written (original kept as common.cuh.cuctrl_orig)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
