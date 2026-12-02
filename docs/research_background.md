# Research background

## Where this comes from

ROCm-CUCtrl distils the *control mechanism* from a research project, ETRS-001 ("Event-Triggered
Resource Scheduling on AMD Radeon 8060S"), whose goal was to re-partition the compute
units of one GPU between two LLM instances at runtime based on workload events. That
project answered its feasibility questions (Gate 01: switching is real, cheap and
correct) and its value question (Gate 02: **NO-GO** – shared CUs beat exclusive halves on
every workload; the oracle controller lost 18.5 % goodput). The scheduler was dropped; the
switching machinery, hardened through 360 logged switches, is what became this tool.

The historical code lived inside a patched `llama.cpp/common.cuh` and a 19-line
`LD_PRELOAD` shim. Neither belongs in a reusable library: the first is application-specific,
the second existed only to work around a global control file. What *is* reusable is a
short list of facts and a short list of operations:

* a CU mask is a property of a HIP stream; `hipExtStreamCreateWithCUMask` /
  `hipExtStreamGetCUMask` are the only public handles;
* the runtime silently rewrites some masks (`0`, out-of-range bits) ⇒ always read back;
* a safe switch is drain → create → verify → rebind → destroy, executed by the
  application's own submission thread;
* the mask change itself is free; the stream rebuild costs ~6.6 ms on the reference GPU;
* a pool of pre-created streams removes the rebuild (ECLIP's idea, ISLPED 2025) – measured
  here at 0.2–10 µs per switch.

## Related literature and projects

* **libsmctrl** (NVIDIA): open-source SM and memory partitioning through the CUDA driver
  API; the reference for a small C interface. Not portable (NVIDIA-only); its repository
  URL was unreachable when checked (see RELATED_PROJECTS.md).
* **ECLIP** (arXiv 2506.12598): energy-aware co-location of inference kernels on
  spatially partitioned GPUs; introduces pre-allocated pools of masked streams to avoid
  repartitioning overhead. Evaluated on NVIDIA hardware; mechanism B here is the AMD/HIP
  counterpart with measured costs.
* **kfd-vgpu** (AMD-AIM): driver-level per-container CU partitioning through KFD patches
  – isolation rather than runtime control; needs a patched kernel.
* **amd-hami-core** (HAMi): pod memory caps for AMD GPUs through an `LD_AUDIT` hook; does
  not touch CU masks.
* **Otterness & Anderson, RTNS 2021** ("Exploring AMD GPU scheduling details by
  experimenting with worst practices"): the basis of `hip_plugin_framework`; the
  community's reference on how RDNA schedules work-groups, and why CU masks do not
  partition memory bandwidth.

## What this tool does and does not claim

It claims: a small, measured, safe way to create, validate, switch and inspect CU-masked
streams in HIP applications, with a per-process control channel and a llama.cpp adapter.

It does **not** claim: speed-ups, isolation of memory bandwidth, support for arbitrary
unmodified applications, or a scheduling policy. **CU partitioning does not guarantee
performance improvements.**
