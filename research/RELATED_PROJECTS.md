# RELATED_PROJECTS — what already exists (checked 2026-12-02)

Facts below come from the projects' public pages/READMEs fetched on 2026-12-02 and from
the ROCm installation on the validation node. Items marked **unverified** were not
confirmed against source code and must be re-checked before being cited.

## Summary table

| Project | Layer / mechanism | Resource controlled | Dynamic at runtime? | Process-scoped? | License | Relation to ROCm-CUCtrl |
|---|---|---|---|---|---|---|
| **ROCm HIP runtime** `hipExtStreamCreateWithCUMask` / `hipExtStreamGetCUMask` | user-space API: create a *new* stream with a mask, read it back | CU (WGP) mask per stream | only by creating a new stream; no API to change an existing stream's mask | yes (per stream) | AMD (MIT/Apache-2.0 with LLVM exception, per ROCm) | **The foundation** we build on; we add validation, safe replacement, readback guard, channel, CLI |
| **`ROC_GLOBAL_CU_MASK`** (HIP runtime env var, undocumented; found in `libamdhip64.so`) | process-wide default mask applied to all streams | CU mask | no (read at init) | yes (per process) | – | Covers the *static* use case with zero code; `cuctrl doctor` reports it. Undocumented → compatibility risk |
| **libsmctrl** (`github.com/maestro-project/libsmctrl`) | NVIDIA-only library for SM (compute-unit) and memory partitioning via the CUDA driver API **unverified** | SM masks, memory partitions | per its paper: create contexts/streams with masks **unverified** | per context | MIT **unverified** | Reference for scope and API style. **Its GitHub URL returned HTTP 404 on 2026-12-02**; re-check before relying on any detail |
| **amd-hami-core** (`Project-HAMi/amd-hami-core`) | `LD_AUDIT` library `libamvgpu.so` injected into pods; hooks ROCm libraries to cap memory | **GPU memory only** (README says nothing about CU masks) | no (set at pod start) | per pod/process | Apache-2.0 | Complementary (k8s memory isolation); no overlap with CU-mask switching |
| **kfd-vgpu** (`AMD-AIM/kfd-vgpu`) | **kernel patches** to amdgpu/KFD: `AMDKFD_IOC_SET_CONTAINER_POLICY(ns_inum, gpu, vram_cap, cu_mask, prio_max)` keyed by PID namespace | VRAM cap, CU partition, queue priority ceiling | per container policy (ioctl), not per-step | per container (enforced in driver; stock HIP confined) | MIT | Different layer: driver-enforced, static, needs a patched kernel + reboot; targets gfx1100/gfx1201 (not gfx1151). Strongest *isolation* story; no runtime switching, no safe-point semantics |
| **yalue/hip_plugin_framework** | research framework to examine concurrent GPU-task scheduling on HIP (Otterness & Anderson, RTNS 2021) | none (observation) | – | – | not stated on page | Prior art for HIP scheduling experiments; not a control tool |
| **yalue/rocm_mega_repo** | modified copies of ROCr/HIP/ROCclr 4.2; README: it *used to* contain a separate API for setting stream CU masks until that support was **upstreamed** | – | – | – | not stated on page | Historical precedent of the upstream HIP API we use |
| **ROCm/amdsmi** (repo deprecated → `ROCm/rocm-systems`) | monitoring + device management library behind `rocm-smi`; docs list compute-partitioning controls (XCD-level modes on data-center parts) **unverified** | clocks, power, partitions (XCC) | static modes | per device | MIT | Device-level, not per-stream; not applicable to gfx1151 |
| **ECLIP** (arXiv 2506.12598, ISLPED 2025) | research (NVIDIA): pre-allocated pools of CU-masked streams to avoid repartitioning overhead | SM/CU masks per stream | yes, via pool selection | per process | paper | Source of the pool idea evaluated here as mechanism B |

## What is already mature

* Creating a stream with a CU mask and reading it back (HIP runtime API) – mature, used by
  PyTorch-ROCm and others for *static* masking.
* Driver-level per-container partitioning – exists as a research/preview project
  (kfd-vgpu) but requires kernel patches.
* Pod memory caps for AMD GPUs in Kubernetes – amd-hami-core / HAMi.

## What is missing (and what ROCm-CUCtrl does)

1. **Runtime switching** of the mask of an *already running* application's stream, without
   restarting it – no public user-space tool offers this for ROCm; the HIP runtime cannot
   change an existing stream, so a safe replacement (drain → create → verify → commit →
   destroy) is needed and nothing provides it.
2. **Validation and readback verification** of masks (the runtime silently rewrites `0`,
   `0xffffffff`, `1<<width`).
3. **Per-process control with authentication** (the historical alternative was one global
   file; `ROC_GLOBAL_CU_MASK` is per process but static and undocumented).
4. **A measured comparison** of recreation vs. a pre-allocated pool on AMD (ECLIP only
   reported NVIDIA).

## Overlap assessment

* **Duplicate development?** No: none of the surveyed projects implements dynamic
  user-space CU-mask switching for ROCm. The underlying API is reused, not re-implemented.
* **Reuse?** We reuse the HIP runtime API directly. We do not reuse libsmctrl (NVIDIA
  driver API, MIT) – not portable; kfd-vgpu (kernel); amd-hami-core (memory only).
* **Better upstream home?** Two contributions would make sense and are recommended:
  1. Document `ROC_GLOBAL_CU_MASK` (or an equivalent) in HIP; today it is only a string in the binary.
  2. Add a HIP runtime API to set the CU mask of an *existing* stream (or to create a
     stream that shares a queue with another). That would remove the stream-replacement
     step entirely and make mechanism A obsolete.
  Until such an API exists, an independent small library + CLI (this project) is the
  right vehicle; the llama.cpp adapter is the natural upstream candidate for llama.cpp
  itself (optional, HIP-only, inert without the env var).

## No claims

This document does not claim that ROCm-CUCtrl is "AMD first", "ROCm first" or "the first"
tool of its kind; the survey above is limited to the listed projects and a single day of
checking.
