# Compatibility

## Verified environment (all numbers in this repository come from it)

| Component | Value |
|---|---|
| GPU | AMD Radeon 8060S (integrated, Ryzen AI Max+ 395), `gfx1151`, 20 mask bits (20 WGPs = 40 CUs), 512 MB VRAM + ~117 GB GTT |
| ROCm / HIP runtime | `hipRuntimeGetVersion()` = 71526333 (7.15), driver same; HIP compiler = ROCm clang (`/opt/rocm/lib/llvm/bin/clang++`) |
| OS / kernel | Ubuntu 24.04.4, kernel 7.0.0-38-generic, glibc 2.39 |
| Compilers | gcc 13.3.0 (Core, Shim), ROCm clang++ (HIP targets), CMake 3.28.3 |
| llama.cpp | `311d4211bf1611ff7ca6b67035a4a07c79766efc`, `GGML_HIP=ON`, `GGML_HIP_GRAPHS=OFF`, `GPU_TARGETS=gfx1151` |
| model used in tests | Qwen3-0.6B (BF16 GGUF), path passed on the command line |

Everything else is **untested**. Run `cuctrl doctor [--probe]` on your machine; it takes a
few seconds and reports every fact below for your runtime.

## Mask semantics on this runtime (measured, see `cuctrl doctor`)

| Requested mask | Readback | Meaning |
|---|---|---|
| `0x000fffff` (all 20 bits) | `0x000fffff` | full |
| `0x000003ff`, `0x000ffc00` | identical | halves; disjoint, union = full |
| `0x00055555` | `0x00055555` | discontiguous masks are accepted unchanged |
| `0x00000001` | `0x00000001` | single WGP; compute-bound kernel 18.7× slower |
| `0xffffffff` | `0x000fffff` | **silently truncated** to the physical width |
| `0x00100000` (bit 20) | `0x000fffff` | **silently becomes full** |
| `0x00000000` | `0x000fffff` | **silently becomes full** |

⇒ `cuctrl_validate_mask` rejects `0` and any bit above `mask_width`; the readback guard
catches everything else. A compute-bound kernel runs 1.99× slower on half the mask bits;
a **bandwidth-bound copy kernel does not** (235 vs 237 GB/s on full vs half; 63 GB/s on a
single WGP) – CU masking limits compute placement, not memory bandwidth.

`cuMaskSize` in `hipExtStreamCreateWithCUMask` is the number of 32-bit words. This tool
uses one word (`mask_width ≤ 32`). Devices with more than 32 mask bits (e.g. MI300-series
with 304 CUs) are **not supported by v1** (`cuctrl_get_caps` still reports them; stream
creation would need multi-word masks).

## `ROC_GLOBAL_CU_MASK`

The runtime binary contains an environment variable `ROC_GLOBAL_CU_MASK` (undocumented in
the public HIP docs as of 7.15). Measured behaviour:

* value parsed as **hex** (`0x3ff` and `3ff` work; `10` means `0x10`, not decimal 10);
* every stream created with `hipStreamCreate`/`hipExtStreamCreateWithCUMask` is bound to
  the global mask ∩ requested mask; `hipExtStreamGetCUMask` reflects it;
* `hipDeviceProp_t.multiProcessorCount` **shrinks** under a global mask (reported 5 for
  `0x3ff`), so it is not a reliable width source;
* `cuctrl_get_caps` reports `global_mask_active=1` and `global_mask`; switching to a mask
  outside that domain is refused with `CUCTRL_E_MASK_GLOBAL`.

Use it for a *static* per-process mask with zero code; do not rely on it for anything
that must be portable across ROCm versions.

## What may differ elsewhere

* **CDNA (MI-series)**: mask bits map to CUs within XCDs; multi-word masks; `cuctrl doctor`
  will show the readback of all-ones – check `mask_width ≤ 32` before using the API.
* **RDNA1/2 (gfx10xx)**: `hipExtStreamCreateWithCUMask` support and WGP granularity are
  not verified.
* **Windows**: the Shim uses Unix sockets and `SO_PEERCRED` (Linux-only). The Core works
  on Windows in principle; the control channel does not.
* **Multi-GPU**: the API carries a device index; the shim supports up to 16 attached
  slots; only one device was available for testing.
* **Other llama.cpp revisions**: the adapter needs the four anchors in `apply_adapter.py`
  to match exactly once; `--check` tells you.
* **`GGML_HIP_GRAPHS=ON`**: a switch is refused during capture (`E_CAPTURE`); launching a
  captured graph on a different pool stream was validated in the standalone HIP test only.
* **Queue limits**: every pool entry and every recreated stream is a hardware queue; HIP
  multiplexes queues beyond the device limit, so keep pools small (≤ 8).
