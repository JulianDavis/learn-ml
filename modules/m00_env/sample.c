/* Sample functions for the Module 0 environment test.
 * Integer-only, no globals, well defined for every input. */
#include <stdint.h>

/* Loop, shifts, multiply and a variable division. The division makes the
 * A32 build call a libgcc helper, which checks that linking works. */
uint32_t mix(uint32_t x, uint32_t rounds)
{
    uint32_t h = 0x811c9dc5u;
    for (uint32_t i = 0; i < rounds; i++) {
        h ^= (x >> (i & 31u)) & 0xffu;
        h *= 0x01000193u;
        x = (x << 5) | (x >> 27);
        x += h / ((x & 15u) + 1u);
    }
    return h ^ x;
}

/* Saturating signed add: branches and a signed result. */
int32_t clamp_add(int32_t a, int32_t b)
{
    int64_t s = (int64_t)a + (int64_t)b;
    if (s > INT32_MAX)
        return INT32_MAX;
    if (s < INT32_MIN)
        return INT32_MIN;
    return (int32_t)s;
}
