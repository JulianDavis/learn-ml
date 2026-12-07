// Source functions for the pilot dataset (Module 4). Read by asmlab/data/pilot.py,
// never compiled as one file: each block becomes its own translation unit.
//
// A block starts with a line of the form
//     //@ name : parameters -> result   [extra: values...]
// parameters: u = uint32_t, i = int32_t, b = a byte buffer, which in C is the
// two parameters (const uint8_t *p, uint32_t n). result: u or i.
// extra: more test values for this function: integers, or "strings" for buffers.
//
// Rules for a function here: it is named f, uses only 32-bit and 8-bit
// integers, reads no globals, calls nothing, has no lookup tables and no
// switch statements (both can put data outside the function, where a listing
// of the function alone would not show it), and has no undefined behaviour
// for any argument values.

//@ popcount : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    while (x != 0) {
        n += x & 1;
        x >>= 1;
    }
    return n;
}

//@ parity : u -> u
uint32_t f(uint32_t x) {
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1;
}

//@ clz : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    if (x == 0)
        return 32;
    while ((x & 0x80000000u) == 0) {
        x <<= 1;
        n++;
    }
    return n;
}

//@ ctz : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    if (x == 0)
        return 32;
    while ((x & 1) == 0) {
        x >>= 1;
        n++;
    }
    return n;
}

//@ bit_reverse : u -> u
uint32_t f(uint32_t x) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < 32; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

//@ bswap : u -> u
uint32_t f(uint32_t x) {
    return (x >> 24) | ((x >> 8) & 0xff00) | ((x << 8) & 0xff0000) | (x << 24);
}

//@ rotl : u u -> u
uint32_t f(uint32_t x, uint32_t k) {
    k &= 31;
    if (k == 0)
        return x;
    return (x << k) | (x >> (32 - k));
}

//@ is_pow2 : u -> u
uint32_t f(uint32_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

//@ next_pow2 : u -> u
uint32_t f(uint32_t x) {
    uint32_t p = 1;
    while (p < x && p < 0x80000000u)
        p <<= 1;
    return p;
}

//@ abs_diff : i i -> u
uint32_t f(int32_t a, int32_t b) {
    if (a > b)
        return (uint32_t)a - (uint32_t)b;
    return (uint32_t)b - (uint32_t)a;
}

//@ clamp : i i i -> i
int32_t f(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo)
        return lo;
    if (x > hi)
        return hi;
    return x;
}

//@ min3 : i i i -> i
int32_t f(int32_t a, int32_t b, int32_t c) {
    int32_t m = a;
    if (b < m)
        m = b;
    if (c < m)
        m = c;
    return m;
}

//@ median3 : i i i -> i
int32_t f(int32_t a, int32_t b, int32_t c) {
    if (a > b) {
        int32_t t = a;
        a = b;
        b = t;
    }
    if (b > c)
        b = c;
    if (a > b)
        b = a;
    return b;
}

//@ sign : i -> i
int32_t f(int32_t x) {
    if (x > 0)
        return 1;
    if (x < 0)
        return -1;
    return 0;
}

//@ gcd : u u -> u
uint32_t f(uint32_t a, uint32_t b) {
    while (b != 0) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

//@ isqrt : u -> u
uint32_t f(uint32_t x) {
    uint32_t r = 0;
    uint32_t bit = 1u << 30;
    while (bit > x)
        bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

//@ ilog2 : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    while (x > 1) {
        x >>= 1;
        n++;
    }
    return n;
}

//@ digit_sum : u -> u
uint32_t f(uint32_t x) {
    uint32_t s = 0;
    while (x != 0) {
        s += x % 10;
        x /= 10;
    }
    return s;
}

//@ num_digits : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 1;
    while (x >= 10) {
        x /= 10;
        n++;
    }
    return n;
}

//@ reverse_digits : u -> u
uint32_t f(uint32_t x) {
    uint32_t r = 0;
    while (x != 0) {
        r = r * 10 + x % 10;
        x /= 10;
    }
    return r;
}

//@ is_palindrome_number : u -> u   extra: 121 1221 12321 123 1001 7 99 4884
uint32_t f(uint32_t x) {
    uint32_t r = 0;
    uint32_t y = x;
    while (y != 0) {
        r = r * 10 + y % 10;
        y /= 10;
    }
    return r == x;
}

//@ collatz_steps : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    while (x > 1 && n < 200) {
        if (x & 1)
            x = 3 * x + 1;
        else
            x >>= 1;
        n++;
    }
    return n;
}

//@ fib : u -> u
uint32_t f(uint32_t n) {
    uint32_t a = 0;
    uint32_t b = 1;
    n &= 63;
    while (n != 0) {
        uint32_t t = a + b;
        a = b;
        b = t;
        n--;
    }
    return a;
}

//@ modpow : u u u -> u
uint32_t f(uint32_t b, uint32_t e, uint32_t m) {
    uint32_t r = 1;
    m = (m & 0xffff) | 1;
    b = (b & 0xffff) % m;
    e &= 0xff;
    while (e != 0) {
        if (e & 1)
            r = r * b % m;
        b = b * b % m;
        e >>= 1;
    }
    return r % m;
}

//@ sat_add : u u -> u
uint32_t f(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    if (s < a)
        return 0xffffffffu;
    return s;
}

//@ sat_sub : u u -> u
uint32_t f(uint32_t a, uint32_t b) {
    if (b > a)
        return 0;
    return a - b;
}

//@ average : u u -> u
uint32_t f(uint32_t a, uint32_t b) {
    return (a & b) + ((a ^ b) >> 1);
}

//@ is_leap_year : u -> u   extra: 1900 2000 2023 2024 2100 1996 400 1600 2400
uint32_t f(uint32_t y) {
    if (y % 400 == 0)
        return 1;
    if (y % 100 == 0)
        return 0;
    return y % 4 == 0;
}

//@ days_in_month : u u -> u   extra: 1 2 3 4 5 6 7 8 9 10 11 12 2 2 2 2024 2023 1900 2000
uint32_t f(uint32_t m, uint32_t y) {
    if (m == 2) {
        if (y % 400 == 0 || (y % 4 == 0 && y % 100 != 0))
            return 29;
        return 28;
    }
    if (m == 4 || m == 6 || m == 9 || m == 11)
        return 30;
    if (m >= 1 && m <= 12)
        return 31;
    return 0;
}

//@ hex_value : u -> i   extra: 47 48 49 57 58 64 65 66 70 71 96 97 98 102 103
int32_t f(uint32_t c) {
    if (c >= '0' && c <= '9')
        return (int32_t)(c - '0');
    if (c >= 'a' && c <= 'f')
        return (int32_t)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F')
        return (int32_t)(c - 'A' + 10);
    return -1;
}

//@ to_upper : u -> u   extra: 96 97 98 109 121 122 123 65 90
uint32_t f(uint32_t c) {
    if (c >= 'a' && c <= 'z')
        return c - 32;
    return c;
}

//@ is_prime : u -> u   extra: 2 3 4 9 11 25 49 97 121 169 7919 65521
uint32_t f(uint32_t x) {
    x &= 0xffff;
    if (x < 2)
        return 0;
    for (uint32_t d = 2; d * d <= x; d++) {
        if (x % d == 0)
            return 0;
    }
    return 1;
}

//@ triangle : u u u -> u   extra: 3 4 5 5 5 7 7 2 2
uint32_t f(uint32_t a, uint32_t b, uint32_t c) {
    a &= 0xff;
    b &= 0xff;
    c &= 0xff;
    if (a + b <= c || a + c <= b || b + c <= a)
        return 0;
    if (a == b && b == c)
        return 3;
    if (a == b || b == c || a == c)
        return 2;
    return 1;
}

//@ gray_decode : u -> u
uint32_t f(uint32_t g) {
    uint32_t x = g;
    while (g != 0) {
        g >>= 1;
        x ^= g;
    }
    return x;
}

//@ bits_in_range : u u u -> u
uint32_t f(uint32_t x, uint32_t lo, uint32_t hi) {
    uint32_t n = 0;
    lo &= 31;
    hi &= 31;
    for (uint32_t i = lo; i <= hi; i++)
        n += (x >> i) & 1;
    return n;
}

//@ sign_extend : u u -> i
int32_t f(uint32_t x, uint32_t bits) {
    uint32_t m;
    bits = (bits & 31) + 1;
    if (bits == 32)
        return (int32_t)x;
    m = 1u << (bits - 1);
    x &= (1u << bits) - 1;
    return (int32_t)((x ^ m) - m);
}

//@ divisor_count : u -> u
uint32_t f(uint32_t x) {
    uint32_t n = 0;
    x = (x & 0xff) + 1;
    for (uint32_t d = 1; d <= x; d++) {
        if (x % d == 0)
            n++;
    }
    return n;
}

//@ choose : u u -> u
uint32_t f(uint32_t n, uint32_t k) {
    uint32_t r = 1;
    n &= 15;
    k &= 15;
    if (k > n)
        return 0;
    for (uint32_t i = 1; i <= k; i++)
        r = r * (n - k + i) / i;
    return r;
}

//@ div_round_up : u u -> u
uint32_t f(uint32_t a, uint32_t b) {
    if (b == 0)
        return 0;
    return a / b + (a % b != 0);
}

//@ overlap : u u u u -> u
uint32_t f(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    uint32_t lo = a0 > b0 ? a0 : b0;
    uint32_t hi = a1 < b1 ? a1 : b1;
    if (hi <= lo)
        return 0;
    return hi - lo;
}

//@ swap_nibbles : u -> u
uint32_t f(uint32_t x) {
    return ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
}

//@ bcd_to_int : u -> u   extra: 0x1234 0x99999999 0x1a 0x00000042 0x10000000
uint32_t f(uint32_t x) {
    uint32_t r = 0;
    uint32_t scale = 1;
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t d = x & 15;
        if (d > 9)
            return 0xffffffffu;
        r += d * scale;
        scale *= 10;
        x >>= 4;
    }
    return r;
}

//@ xorshift : u -> u
uint32_t f(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

//@ blend : u u u -> u
uint32_t f(uint32_t a, uint32_t b, uint32_t t) {
    a &= 0xff;
    b &= 0xff;
    t &= 0xff;
    return (a * (255 - t) + b * t + 127) / 255;
}

//@ sum_bytes : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i++)
        s += p[i];
    return s;
}

//@ xor_bytes : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t x = 0;
    for (uint32_t i = 0; i < n; i++)
        x ^= p[i];
    return x;
}

//@ count_byte : b u -> u
uint32_t f(const uint8_t *p, uint32_t n, uint32_t c) {
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] == c)
            k++;
    }
    return k;
}

//@ find_byte : b u -> i
int32_t f(const uint8_t *p, uint32_t n, uint32_t c) {
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] == c)
            return (int32_t)i;
    }
    return -1;
}

//@ find_last_byte : b u -> i
int32_t f(const uint8_t *p, uint32_t n, uint32_t c) {
    while (n != 0) {
        n--;
        if (p[n] == c)
            return (int32_t)n;
    }
    return -1;
}

//@ max_byte : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] > m)
            m = p[i];
    }
    return m;
}

//@ min_index : b -> i
int32_t f(const uint8_t *p, uint32_t n) {
    uint32_t best = 0;
    if (n == 0)
        return -1;
    for (uint32_t i = 1; i < n; i++) {
        if (p[i] < p[best])
            best = i;
    }
    return (int32_t)best;
}

//@ is_sorted : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    for (uint32_t i = 1; i < n; i++) {
        if (p[i - 1] > p[i])
            return 0;
    }
    return 1;
}

//@ strnlen : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t i = 0;
    while (i < n && p[i] != 0)
        i++;
    return i;
}

//@ fletcher16 : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t a = 0;
    uint32_t b = 0;
    for (uint32_t i = 0; i < n; i++) {
        a = (a + p[i]) % 255;
        b = (b + a) % 255;
    }
    return (b << 8) | a;
}

//@ adler32 : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t a = 1;
    uint32_t b = 0;
    for (uint32_t i = 0; i < n; i++) {
        a = (a + p[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

//@ crc8 : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t crc = 0;
    for (uint32_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (uint32_t k = 0; k < 8; k++) {
            if (crc & 0x80)
                crc = ((crc << 1) ^ 0x07) & 0xff;
            else
                crc = (crc << 1) & 0xff;
        }
    }
    return crc;
}

//@ djb2 : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t h = 5381;
    for (uint32_t i = 0; i < n; i++)
        h = h * 33 + p[i];
    return h;
}

//@ fnv1a : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t h = 0x811c9dc5u;
    for (uint32_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x01000193u;
    }
    return h;
}

//@ popcount_bytes : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = p[i];
        while (v != 0) {
            k += v & 1;
            v >>= 1;
        }
    }
    return k;
}

//@ longest_run : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t best = 0;
    uint32_t run = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (i != 0 && p[i] == p[i - 1])
            run++;
        else
            run = 1;
        if (run > best)
            best = run;
    }
    return best;
}

//@ parse_uint : b -> u   extra: "12345" "007" "42abc" "9" "4294967295" "x1" "100 200" "65536"
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] < '0' || p[i] > '9')
            break;
        v = v * 10 + (p[i] - '0');
    }
    return v;
}

//@ is_palindrome : b -> u   extra: "abcba" "abccba" "abcda" "aa" "ab" "racecar" "racecars"
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t i = 0;
    uint32_t j = n;
    while (i + 1 < j) {
        j--;
        if (p[i] != p[j])
            return 0;
        i++;
    }
    return 1;
}

//@ count_words : b -> u   extra: "one two three" "  lead" "trail  " "a  b" " " "word"
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t words = 0;
    uint32_t in_word = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] == ' ') {
            in_word = 0;
        } else if (!in_word) {
            in_word = 1;
            words++;
        }
    }
    return words;
}

//@ equal_halves : b -> u   extra: "abab" "abcabc" "abcabd" "aa" "ab" "xyzxyzq" "abcdabce"
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t h = n / 2;
    for (uint32_t i = 0; i < h; i++) {
        if (p[i] != p[h + i])
            return 0;
    }
    return 1;
}

//@ inet_checksum : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t s = 0;
    uint32_t i = 0;
    while (i + 1 < n) {
        s += ((uint32_t)p[i] << 8) | p[i + 1];
        i += 2;
    }
    if (i < n)
        s += (uint32_t)p[i] << 8;
    while (s >> 16)
        s = (s & 0xffff) + (s >> 16);
    return ~s & 0xffff;
}

//@ count_rising : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t k = 0;
    for (uint32_t i = 1; i < n; i++) {
        if (p[i] > p[i - 1])
            k++;
    }
    return k;
}

//@ majority_high : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t high = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] >= 0x80)
            high++;
    }
    return high * 2 > n;
}

//@ rle_length : b -> u   extra: "aaabbb" "abc" "aabbaabb" "zzzzzzzzzz"
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t out = 0;
    uint32_t i = 0;
    while (i < n) {
        uint32_t run = 1;
        while (i + run < n && run < 255 && p[i + run] == p[i])
            run++;
        out += 2;
        i += run;
    }
    return out;
}

//@ utf8_length : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        if ((p[i] & 0xc0) != 0x80)
            k++;
    }
    return k;
}

//@ all_hex : b -> u   extra: "deadBEEF" "0123456789" "abcdefg" "12 34" "G" "f" "A0"
uint32_t f(const uint8_t *p, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c = p[i];
        uint32_t ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok)
            return 0;
    }
    return n != 0;
}

//@ read_be : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t v = 0;
    if (n > 4)
        n = 4;
    for (uint32_t i = 0; i < n; i++)
        v = (v << 8) | p[i];
    return v;
}

//@ varint_decode : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t v = 0;
    uint32_t shift = 0;
    for (uint32_t i = 0; i < n && shift < 32; i++) {
        v |= (uint32_t)(p[i] & 0x7f) << shift;
        if ((p[i] & 0x80) == 0)
            break;
        shift += 7;
    }
    return v;
}

//@ sum_even_index : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i += 2)
        s += p[i];
    return s;
}

//@ lrc : b -> u
uint32_t f(const uint8_t *p, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i++)
        s += p[i];
    return (0 - s) & 0xff;
}
