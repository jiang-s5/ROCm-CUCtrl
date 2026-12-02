/*
 * Unit tests for the pure parts of the core (no GPU required).
 *   build/tests/unit/cuctrl_test_validate
 */
#include "cuctrl.h"

#include <stdio.h>
#include <string.h>

static int g_fail = 0;

#define CHECK(cond, name) do { if (cond) printf("PASS %s\n", name); else { printf("FAIL %s (%s:%d)\n", name, __FILE__, __LINE__); g_fail++; } } while (0)

int main(void) {
    cuctrl_caps_t c;
    memset(&c, 0, sizeof c);
    c.device = 0;
    c.mask_width = 20;
    c.phys_mask = 0x000fffffu;
    c.global_mask = 0x000fffffu;
    c.global_mask_active = 0;
    c.cu_mask_supported = 1;

    /* physical domain: 20 valid bits, any non-empty subset is accepted */
    CHECK(cuctrl_validate_mask(&c, 0x000fffffu) == CUCTRL_OK,          "validate full mask");
    CHECK(cuctrl_validate_mask(&c, 0x000003ffu) == CUCTRL_OK,          "validate low half");
    CHECK(cuctrl_validate_mask(&c, 0x000ffc00u) == CUCTRL_OK,          "validate high half");
    CHECK(cuctrl_validate_mask(&c, 0x00000001u) == CUCTRL_OK,          "validate single bit");
    CHECK(cuctrl_validate_mask(&c, 0x00055555u) == CUCTRL_OK,          "validate discontiguous mask");

    /* rejected masks */
    CHECK(cuctrl_validate_mask(&c, 0x00000000u) == CUCTRL_E_MASK_ZERO, "reject zero mask");
    CHECK(cuctrl_validate_mask(&c, 0x00100000u) == CUCTRL_E_MASK_RANGE, "reject bit 20");
    CHECK(cuctrl_validate_mask(&c, 0xffffffffu) == CUCTRL_E_MASK_RANGE, "reject all-ones (truncated by runtime)");
    CHECK(cuctrl_validate_mask(&c, 0x80000000u) == CUCTRL_E_MASK_RANGE, "reject bit 31");
    CHECK(cuctrl_validate_mask(NULL, 0x3ffu) == CUCTRL_E_ARG,          "reject null caps");

    /* global mask domain (ROC_GLOBAL_CU_MASK active) */
    c.global_mask_active = 1;
    c.global_mask = 0x000003ffu;
    CHECK(cuctrl_validate_mask(&c, 0x000003ffu) == CUCTRL_OK,           "global: low half allowed");
    CHECK(cuctrl_validate_mask(&c, 0x00000001u) == CUCTRL_OK,           "global: subset allowed");
    CHECK(cuctrl_validate_mask(&c, 0x000ffc00u) == CUCTRL_E_MASK_GLOBAL, "global: high half rejected");
    CHECK(cuctrl_validate_mask(&c, 0x000fffffu) == CUCTRL_E_MASK_GLOBAL, "global: full mask rejected");

    /* status strings */
    CHECK(cuctrl_strerror(CUCTRL_OK) != NULL && cuctrl_strerror(CUCTRL_E_READBACK) != NULL, "strerror non-null");
    CHECK(cuctrl_strerror(99999) != NULL, "strerror unknown");

    printf("UNIT TESTS %s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
