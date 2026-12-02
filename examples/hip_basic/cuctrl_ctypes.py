#!/usr/bin/env python3
"""ctypes binding of the ROCm-CUCtrl Core (no compiler, no Python package needed).

    python3 cuctrl_ctypes.py [libpath]        # self-test: caps, validate, create, switch, destroy

The control channel (CLI -> managed process) is a plain Unix socket and needs no binding
at all; see docs/api.md.
"""
import ctypes as C
import os
import sys


class Caps(C.Structure):
    _fields_ = [("device", C.c_int), ("name", C.c_char * 128), ("gcn_arch", C.c_char * 256),
                ("runtime_version", C.c_int), ("driver_version", C.c_int), ("hip_mp_count", C.c_int),
                ("mask_width", C.c_int), ("phys_mask", C.c_uint32), ("global_mask", C.c_uint32),
                ("global_mask_active", C.c_int), ("cu_mask_supported", C.c_int)]


class Stats(C.Structure):
    _fields_ = [("status", C.c_int), ("sham", C.c_int), ("hip_error", C.c_int),
                ("from_mask", C.c_uint32), ("to_mask", C.c_uint32), ("readback", C.c_uint32),
                ("sync_us", C.c_double), ("create_us", C.c_double), ("readback_us", C.c_double),
                ("commit_us", C.c_double), ("destroy_us", C.c_double), ("fence_us", C.c_double),
                ("total_us", C.c_double), ("cmd_to_effective_us", C.c_double)]


class CuCtrl:
    def __init__(self, libpath=None):
        libpath = libpath or os.environ.get("CUCTRL_LIB") or "libcuctrl.so.0"
        self.lib = C.CDLL(libpath)
        self.lib.cuctrl_get_caps.argtypes = [C.c_int, C.POINTER(Caps)]
        self.lib.cuctrl_validate_mask.argtypes = [C.POINTER(Caps), C.c_uint32]
        self.lib.cuctrl_stream_create.argtypes = [C.c_int, C.c_uint32, C.POINTER(C.c_void_p), C.POINTER(Stats)]
        self.lib.cuctrl_stream_switch.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p, C.c_uint, C.POINTER(Stats)]
        self.lib.cuctrl_stream_handle.restype = C.c_void_p
        self.lib.cuctrl_stream_handle.argtypes = [C.c_void_p]
        self.lib.cuctrl_stream_info.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        self.lib.cuctrl_stream_destroy.argtypes = [C.c_void_p]
        self.lib.cuctrl_strerror.restype = C.c_char_p
        self.lib.cuctrl_strerror.argtypes = [C.c_int]

    def caps(self, device=-1):
        c = Caps()
        st = self.lib.cuctrl_get_caps(device, C.byref(c))
        if st != 0:
            raise OSError("cuctrl_get_caps -> %d %s" % (st, self.lib.cuctrl_strerror(st).decode()))
        return c

    def create(self, device, mask):
        h, s = C.c_void_p(), Stats()
        st = self.lib.cuctrl_stream_create(device, mask, C.byref(h), C.byref(s))
        if st != 0:
            raise OSError("cuctrl_stream_create(0x%x) -> %d %s" % (mask, st, self.lib.cuctrl_strerror(st).decode()))
        return h, s

    def switch(self, h, mask, flags=0):
        s = Stats()
        st = self.lib.cuctrl_stream_switch(h, mask, None, None, flags, C.byref(s))
        return st, s

    def destroy(self, h):
        return self.lib.cuctrl_stream_destroy(h)


if __name__ == "__main__":
    cc = CuCtrl(sys.argv[1] if len(sys.argv) > 1 else None)
    c = cc.caps()
    print("device %d %s %s runtime %d mask_bits %d phys 0x%08x supported %d" %
          (c.device, c.name.decode(), c.gcn_arch.decode(), c.runtime_version, c.mask_width, c.phys_mask, c.cu_mask_supported))
    print("validate(0x0) -> %d (%s); validate(0x%x) -> %d" % (cc.lib.cuctrl_validate_mask(C.byref(c), 0),
          cc.lib.cuctrl_strerror(-10).decode(), 1 << c.mask_width, cc.lib.cuctrl_validate_mask(C.byref(c), 1 << c.mask_width)))
    if c.cu_mask_supported:
        full = c.global_mask
        half = full & ((1 << (c.mask_width // 2)) - 1)
        h, s = cc.create(c.device, full)
        print("create full: readback 0x%08x create_us %.1f" % (s.readback, s.create_us))
        st, s = cc.switch(h, half)
        print("switch -> half: status %d readback 0x%08x total_us %.1f" % (st, s.readback, s.total_us))
        st, s = cc.switch(h, full)
        print("switch -> full: status %d readback 0x%08x total_us %.1f" % (st, s.readback, s.total_us))
        cc.destroy(h)
