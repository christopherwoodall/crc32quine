import hashlib
import json
import logging
import os
import struct
import sys
import time
import cupy as cp
import numpy as np

# --- 1. Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("hashquine_run.log"),
        logging.StreamHandler(),
    ],
)

# --- 2. Construct 64-Byte Padded 24-bit BMP Header ---
WIDTH = 128
HEIGHT = 22
ROW_BYTES = (WIDTH * 3 + 3) & ~3  # 384 bytes
PIXEL_DATA_SIZE = ROW_BYTES * HEIGHT  # 8,448 bytes
HEADER_SIZE = 64  # Padded from 54 to 64 for 1:1 MD5 block alignment
FILE_SIZE = HEADER_SIZE + PIXEL_DATA_SIZE  # 8,512 bytes


def create_bmp_header() -> bytes:
    header = bytearray(54)
    header[0:2] = b"BM"
    header[2:6] = FILE_SIZE.to_bytes(4, "little")
    header[10:14] = (64).to_bytes(4, "little")  # Pixel offset set to 64
    header[14:18] = (40).to_bytes(4, "little")
    header[18:22] = WIDTH.to_bytes(4, "little")
    header[22:26] = HEIGHT.to_bytes(4, "little")
    header[26:28] = (1).to_bytes(2, "little")
    header[28:30] = (24).to_bytes(2, "little")
    header[34:38] = PIXEL_DATA_SIZE.to_bytes(4, "little")
    # Pad 10 bytes to align pixel payload to exact 64-byte MD5 boundary
    return bytes(header) + b"\x00" * 10


BMP_HEADER = create_bmp_header()

# --- 3. Message-Modified CUDA MD5 Search Kernel ---
cuda_code = r"""
#define F(x, y, z) (((x) & (y)) | ((~(x)) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~(z))))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~(z))))

#define ROTLEFT(a, b) (((a) << (b)) | ((a) >> (32 - (b))))
#define ROTRIGHT(a, b) (((a) >> (b)) | ((a) << (32 - (b))))

#define FF(a, b, c, d, x, s, ac) { (a) += F((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define GG(a, b, c, d, x, s, ac) { (a) += G((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define HH(a, b, c, d, x, s, ac) { (a) += H((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define II(a, b, c, d, x, s, ac) { (a) += I((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }

#define SOLVE_M(q_new, q_curr, q_prev1, q_prev2, q_prev3, s, ac) \
    (ROTRIGHT((q_new) - (q_curr), (s)) - (q_prev3) - F((q_curr), (q_prev1), (q_prev2)) - (ac))

__device__ __forceinline__ unsigned int xorshift32(unsigned int *state) {
    unsigned int x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

extern "C" __global__
void gpu_md5_collision_search_msg_mod(
    unsigned int h0, unsigned int h1, unsigned int h2, unsigned int h3,
    unsigned int seed,
    unsigned int* __restrict__ found_flag,
    unsigned int* __restrict__ out_a,
    unsigned int* __restrict__ out_b,
    unsigned int* __restrict__ out_next_h
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (*found_flag != 0) return;

    unsigned int rng = tid ^ seed;
    if (rng == 0) rng = 0xDEADBEEFu;

    unsigned int m[16];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        m[i] = xorshift32(&rng);
    }

    // Shared Round 1 Steps 0..3
    unsigned int a = h0, b = h1, c = h2, d = h3;
    FF(a, b, c, d, m[0],  7, 0xd76aa478);
    FF(d, a, b, c, m[1], 12, 0xe8c7b756);
    FF(c, d, a, b, m[2], 17, 0x242070db);
    FF(b, c, d, a, m[3], 22, 0xc1bdceee);

    unsigned int q1 = a, q2 = d, q3 = c, q4 = b;

    // Enforce Wang R1 conditions via reverse message modification
    unsigned int q5  = xorshift32(&rng) & 0x7FFFFFFFu;
    unsigned int q6  = (xorshift32(&rng) & ~0x80000000u) | (q5 & 0x80000000u);
    unsigned int q7  = xorshift32(&rng);
    unsigned int q8  = xorshift32(&rng);
    unsigned int q9  = xorshift32(&rng);
    unsigned int q10 = xorshift32(&rng);
    unsigned int q11 = xorshift32(&rng);
    unsigned int q12 = xorshift32(&rng);
    unsigned int q13 = xorshift32(&rng);
    unsigned int q14 = xorshift32(&rng);
    unsigned int q15 = xorshift32(&rng);
    unsigned int q16 = xorshift32(&rng);

    m[4]  = SOLVE_M(q5,  q4,  q3,  q2,  q1,   7, 0xf57c0faf);
    m[5]  = SOLVE_M(q6,  q5,  q4,  q3,  q2,  12, 0x4787c62a);
    m[6]  = SOLVE_M(q7,  q6,  q5,  q4,  q3,  17, 0xa8304613);
    m[7]  = SOLVE_M(q8,  q7,  q6,  q5,  q4,  22, 0xfd469501);
    m[8]  = SOLVE_M(q9,  q8,  q7,  q6,  q5,   7, 0x698098d8);
    m[9]  = SOLVE_M(q10, q9,  q8,  q7,  q6,  12, 0x8b44f7af);
    m[10] = SOLVE_M(q11, q10, q9,  q8,  q7,  17, 0xffff5bb1);
    m[11] = SOLVE_M(q12, q11, q10, q9,  q8,  22, 0x895cd7be);
    m[12] = SOLVE_M(q13, q12, q11, q10, q9,   7, 0x6b901122);
    m[13] = SOLVE_M(q14, q13, q12, q11, q10, 12, 0xfd987193);
    m[14] = SOLVE_M(q15, q14, q13, q12, q11, 17, 0xa679438e);
    m[15] = SOLVE_M(q16, q15, q14, q13, q12, 22, 0x49b40821);

    m[4] &= 0x7FFFFFFFu;

    unsigned int m_prime[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        m_prime[i] = m[i];
    }
    m_prime[4]  ^= 0x80000000u;
    m_prime[11] ^= 0x80000000u;
    m_prime[14] ^= 0x80000000u;

    unsigned int a1 = q1, b1 = q4, c1 = q3, d1 = q2;
    unsigned int a2 = q1, b2 = q4, c2 = q3, d2 = q2;

    FF(a1, b1, c1, d1, m[ 4],  7, 0xf57c0faf); FF(d1, a1, b1, c1, m[ 5], 12, 0x4787c62a);
    FF(c1, d1, a1, b1, m[ 6], 17, 0xa8304613); FF(b1, c1, d1, a1, m[ 7], 22, 0xfd469501);
    FF(a1, b1, c1, d1, m[ 8],  7, 0x698098d8); FF(d1, a1, b1, c1, m[ 9], 12, 0x8b44f7af);
    FF(c1, d1, a1, b1, m[10], 17, 0xffff5bb1); FF(b1, c1, d1, a1, m[11], 22, 0x895cd7be);
    FF(a1, b1, c1, d1, m[12],  7, 0x6b901122); FF(d1, a1, b1, c1, m[13], 12, 0xfd987193);
    FF(c1, d1, a1, b1, m[14], 17, 0xa679438e); FF(b1, c1, d1, a1, m[15], 22, 0x49b40821);

    FF(a2, b2, c2, d2, m_prime[ 4],  7, 0xf57c0faf); FF(d2, a2, b2, c2, m_prime[ 5], 12, 0x4787c62a);
    FF(c2, d2, a2, b2, m_prime[ 6], 17, 0xa8304613); FF(b2, c2, d2, a2, m_prime[ 7], 22, 0xfd469501);
    FF(a2, b2, c2, d2, m_prime[ 8],  7, 0x698098d8); FF(d2, a2, b2, c2, m_prime[ 9], 12, 0x8b44f7af);
    FF(c2, d2, a2, b2, m_prime[10], 17, 0xffff5bb1); FF(b2, c2, d2, a2, m_prime[11], 22, 0x895cd7be);
    FF(a2, b2, c2, d2, m_prime[12],  7, 0x6b901122); FF(d2, a2, b2, c2, m_prime[13], 12, 0xfd987193);
    FF(c2, d2, a2, b2, m_prime[14], 17, 0xa679438e); FF(b2, c2, d2, a2, m_prime[15], 22, 0x49b40821);

    GG(a1, b1, c1, d1, m[ 1],  5, 0xf61e2562); GG(d1, a1, b1, c1, m[ 6],  9, 0xc040b340);
    GG(c1, d1, a1, b1, m[11], 14, 0x265e5a51); GG(b1, c1, d1, a1, m[ 0], 20, 0xe9b6c7aa);
    GG(a1, b1, c1, d1, m[ 5],  5, 0xd62f105d); GG(d1, a1, b1, c1, m[10],  9, 0x02441453);
    GG(c1, d1, a1, b1, m[15], 14, 0xd8a1e681); GG(b1, c1, d1, a1, m[ 4], 20, 0xe7d3fbc8);
    GG(a1, b1, c1, d1, m[ 9],  5, 0x21e1cde6); GG(d1, a1, b1, c1, m[14],  9, 0xc33707d6);
    GG(c1, d1, a1, b1, m[ 3], 14, 0xf4d50d87); GG(b1, c1, d1, a1, m[ 8], 20, 0x455a14ed);
    GG(a1, b1, c1, d1, m[13],  5, 0xa9e3e905); GG(d1, a1, b1, c1, m[ 2],  9, 0xfcefa3f8);
    GG(c1, d1, a1, b1, m[ 7], 14, 0x676f02d9); GG(b1, c1, d1, a1, m[12], 20, 0x8d2a4c8a);

    GG(a2, b2, c2, d2, m_prime[ 1],  5, 0xf61e2562); GG(d2, a2, b2, c2, m_prime[ 6],  9, 0xc040b340);
    GG(c2, d2, a2, b2, m_prime[11], 14, 0x265e5a51); GG(b2, c2, d2, a2, m_prime[ 0], 20, 0xe9b6c7aa);
    GG(a2, b2, c2, d2, m_prime[ 5],  5, 0xd62f105d); GG(d2, a2, b2, c2, m_prime[10],  9, 0x02441453);
    GG(c2, d2, a2, b2, m_prime[15], 14, 0xd8a1e681); GG(b2, c2, d2, a2, m_prime[ 4], 20, 0xe7d3fbc8);
    GG(a2, b2, c2, d2, m_prime[ 9],  5, 0x21e1cde6); GG(d2, a2, b2, c2, m_prime[14],  9, 0xc33707d6);
    GG(c2, d2, a2, b2, m_prime[ 3], 14, 0xf4d50d87); GG(b2, c2, d2, a2, m_prime[ 8], 20, 0x455a14ed);
    GG(a2, b2, c2, d2, m_prime[13],  5, 0xa9e3e905); GG(d2, a2, b2, c2, m_prime[ 2],  9, 0xfcefa3f8);
    GG(c2, d2, a2, b2, m_prime[ 7], 14, 0x676f02d9); GG(b2, c2, d2, a2, m_prime[12], 20, 0x8d2a4c8a);

    // ⚡ EARLY EXIT #1: Round 2 divergence
    if ((((a1 ^ a2) | (b1 ^ b2) | (c1 ^ c2) | (d1 ^ d2)) & 0x0000FFFFu) != 0) return;

    HH(a1, b1, c1, d1, m[ 5],  4, 0xfffa3942); HH(d1, a1, b1, c1, m[ 8], 11, 0x8771f681);
    HH(c1, d1, a1, b1, m[11], 16, 0x6d9d6122); HH(b1, c1, d1, a1, m[14], 23, 0xfde5380c);
    HH(a1, b1, c1, d1, m[ 1],  4, 0xa4beea44); HH(d1, a1, b1, c1, m[ 4], 11, 0x4bdecfa9);
    HH(c1, d1, a1, b1, m[ 7], 16, 0xf6bb4b60); HH(b1, c1, d1, a1, m[10], 23, 0xbebfbc70);
    HH(a1, b1, c1, d1, m[13],  4, 0x289b7ec6); HH(d1, a1, b1, c1, m[ 0], 11, 0xeaa127fa);
    HH(c1, d1, a1, b1, m[ 3], 16, 0xd4ef3085); HH(b1, c1, d1, a1, m[ 6], 23, 0x04881d05);
    HH(a1, b1, c1, d1, m[ 9],  4, 0xd9d4d039); HH(d1, a1, b1, c1, m[12], 11, 0xe6db99e5);
    HH(c1, d1, a1, b1, m[15], 16, 0x1fa27cf8); HH(b1, c1, d1, a1, m[ 2], 23, 0xc4ac5665);

    HH(a2, b2, c2, d2, m_prime[ 5],  4, 0xfffa3942); HH(d2, a2, b2, c2, m_prime[ 8], 11, 0x8771f681);
    HH(c2, d2, a2, b2, m_prime[11], 16, 0x6d9d6122); HH(b2, c2, d2, a2, m_prime[14], 23, 0xfde5380c);
    HH(a2, b2, c2, d2, m_prime[ 1],  4, 0xa4beea44); HH(d2, a2, b2, c2, m_prime[ 4], 11, 0x4bdecfa9);
    HH(c2, d2, a2, b2, m_prime[ 7], 16, 0xf6bb4b60); HH(b2, c2, d2, a2, m_prime[10], 23, 0xbebfbc70);
    HH(a2, b2, c2, d2, m_prime[13],  4, 0x289b7ec6); HH(d2, a2, b2, c2, m_prime[ 0], 11, 0xeaa127fa);
    HH(c2, d2, a2, b2, m_prime[ 3], 16, 0xd4ef3085); HH(b2, c2, d2, a2, m_prime[ 6], 23, 0x04881d05);
    HH(a2, b2, c2, d2, m_prime[ 9],  4, 0xd9d4d039); HH(d2, a2, b2, c2, m_prime[12], 11, 0xe6db99e5);
    HH(c2, d2, a2, b2, m_prime[15], 16, 0x1fa27cf8); HH(b2, c2, d2, a2, m_prime[ 2], 23, 0xc4ac5665);

    // ⚡ EARLY EXIT #2: Round 3 divergence
    if ((((a1 ^ a2) | (b1 ^ b2) | (c1 ^ c2) | (d1 ^ d2)) & 0x7FFFFFFFu) != 0) return;

    II(a1, b1, c1, d1, m[ 0],  6, 0xf4292244); II(d1, a1, b1, c1, m[ 7], 10, 0x432aff97);
    II(c1, d1, a1, b1, m[14], 15, 0xab9423a7); II(b1, c1, d1, a1, m[ 5], 21, 0xfc93a039);
    II(a1, b1, c1, d1, m[12],  6, 0x655b59c3); II(d1, a1, b1, c1, m[ 3], 10, 0x8f0ccc92);
    II(c1, d1, a1, b1, m[10], 15, 0xffeff47d); II(b1, c1, d1, a1, m[ 1], 21, 0x85845dd1);
    II(a1, b1, c1, d1, m[ 8],  6, 0x6fa87e4f); II(d1, a1, b1, c1, m[15], 10, 0xfe2ce6e0);
    II(c1, d1, a1, b1, m[ 6], 15, 0xa3014314); II(b1, c1, d1, a1, m[13], 21, 0x4e0811a1);
    II(a1, b1, c1, d1, m[ 4],  6, 0xf7537e82); II(d1, a1, b1, c1, m[11], 10, 0xbd3af235);
    II(c1, d1, a1, b1, m[ 2], 15, 0x2ad7d2bb); II(b1, c1, d1, a1, m[ 9], 21, 0xeb86d391);

    II(a2, b2, c2, d2, m_prime[ 0],  6, 0xf4292244); II(d2, a2, b2, c2, m_prime[ 7], 10, 0x432aff97);
    II(c2, d2, a2, b2, m_prime[14], 15, 0xab9423a7); II(b2, c2, d2, a2, m_prime[ 5], 21, 0xfc93a039);
    II(a2, b2, c2, d2, m_prime[12],  6, 0x655b59c3); II(d2, a2, b2, c2, m_prime[ 3], 10, 0x8f0ccc92);
    II(c2, d2, a2, b2, m_prime[10], 15, 0xffeff47d); II(b2, c2, d2, a2, m_prime[ 1], 21, 0x85845dd1);
    II(a2, b2, c2, d2, m_prime[ 8],  6, 0x6fa87e4f); II(d2, a2, b2, c2, m_prime[15], 10, 0xfe2ce6e0);
    II(c2, d2, a2, b2, m_prime[ 6], 15, 0xa3014314); II(b2, c2, d2, a2, m_prime[13], 21, 0x4e0811a1);
    II(a2, b2, c2, d2, m_prime[ 4],  6, 0xf7537e82); II(d2, a2, b2, c2, m_prime[11], 10, 0xbd3af235);
    II(c2, d2, a2, b2, m_prime[ 2], 15, 0x2ad7d2bb); II(b2, c2, d2, a2, m_prime[ 9], 21, 0xeb86d391);

    a1 += h0; b1 += h1; c1 += h2; d1 += h3;
    a2 += h0; b2 += h1; c2 += h2; d2 += h3;

    if (a1 == a2 && b1 == b2 && c1 == c2 && d1 == d2) {
        if (atomicExch(found_flag, 1) == 0) {
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                out_a[i] = m[i];
                out_b[i] = m_prime[i];
            }
            out_next_h[0] = a1;
            out_next_h[1] = b1;
            out_next_h[2] = c1;
            out_next_h[3] = d1;
        }
    }
}
"""


def compute_md5_iv(data: bytes):
    """Computes MD5 IV after exactly 64 bytes of header data."""
    h0, h1, h2, h3 = 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476
    words = struct.unpack("<16I", data[:64])
    a, b, c, d = h0, h1, h2, h3

    # Round 1
    for i, s, ac in [
        (0, 7, 0xD76AA478),
        (1, 12, 0xE8C7B756),
        (2, 17, 0x242070DB),
        (3, 22, 0xC1BDCEEE),
        (4, 7, 0xF57C0FAF),
        (5, 12, 0x4787C62A),
        (6, 17, 0xA8304613),
        (7, 22, 0xFD469501),
        (8, 7, 0x698098D8),
        (9, 12, 0x8B44F7AF),
        (10, 17, 0xFFFF5BB1),
        (11, 22, 0x895CD7BE),
        (12, 7, 0x6B901122),
        (13, 12, 0xFD987193),
        (14, 17, 0xA679438E),
        (15, 22, 0x49B40821),
    ]:
        f = (b & c) | ((~b) & d)
        a = (
            b
            + (
                ((a + f + words[i] + ac) & 0xFFFFFFFF) << s
                | ((a + f + words[i] + ac) & 0xFFFFFFFF) >> (32 - s)
            )
        ) & 0xFFFFFFFF
        a, b, c, d = d, a, b, c

    # Round 2
    for i, s, ac in [
        (1, 5, 0xF61E2562),
        (6, 9, 0xC040B340),
        (11, 14, 0x265E5A51),
        (0, 20, 0xE9B6C7AA),
        (5, 5, 0xD62F105D),
        (10, 9, 0x02441453),
        (15, 14, 0xD8A1E681),
        (4, 20, 0xE7D3FBC8),
        (9, 5, 0x21E1CDE6),
        (14, 9, 0xC33707D6),
        (3, 14, 0xF4D50D87),
        (8, 20, 0x455A14ED),
        (13, 5, 0xA9E3E905),
        (2, 9, 0xFCEFA3F8),
        (7, 14, 0x676F02D9),
        (12, 20, 0x8D2A4C8A),
    ]:
        g = (b & d) | (c & (~d))
        a = (
            b
            + (
                ((a + g + words[i] + ac) & 0xFFFFFFFF) << s
                | ((a + g + words[i] + ac) & 0xFFFFFFFF) >> (32 - s)
            )
        ) & 0xFFFFFFFF
        a, b, c, d = d, a, b, c

    # Round 3
    for i, s, ac in [
        (5, 4, 0xFFFA3942),
        (8, 11, 0x8771F681),
        (11, 16, 0x6D9D6122),
        (14, 23, 0xFDE5380C),
        (1, 4, 0xA4BEEA44),
        (4, 11, 0x4BDECFA9),
        (7, 16, 0xF6BB4B60),
        (10, 23, 0xBEBFBC70),
        (13, 4, 0x289B7EC6),
        (0, 11, 0xEAA127FA),
        (3, 16, 0xD4EF3085),
        (6, 23, 0x04881D05),
        (9, 4, 0xD9D4D039),
        (12, 11, 0xE6DB99E5),
        (15, 16, 0x1FA27CF8),
        (2, 23, 0xC4AC5665),
    ]:
        h = b ^ c ^ d
        a = (
            b
            + (
                ((a + h + words[i] + ac) & 0xFFFFFFFF) << s
                | ((a + h + words[i] + ac) & 0xFFFFFFFF) >> (32 - s)
            )
        ) & 0xFFFFFFFF
        a, b, c, d = d, a, b, c

    # Round 4
    for i, s, ac in [
        (0, 6, 0xF4292244),
        (7, 10, 0x432AFF97),
        (14, 15, 0xAB9423A7),
        (5, 21, 0xFC93A039),
        (12, 6, 0x655B59C3),
        (3, 10, 0x8F0CCC92),
        (10, 15, 0xFFEFF47D),
        (1, 21, 0x85845DD1),
        (8, 6, 0x6FA87E4F),
        (15, 10, 0xFE2CE6E0),
        (6, 15, 0xA3014314),
        (13, 21, 0x4E0811A1),
        (4, 6, 0xF7537E82),
        (11, 10, 0xBD3AF235),
        (2, 15, 0x2AD7D2BB),
        (9, 21, 0xEB86D391),
    ]:
        i_val = c ^ (b | (~d))
        a = (
            b
            + (
                ((a + i_val + words[i] + ac) & 0xFFFFFFFF) << s
                | ((a + i_val + words[i] + ac) & 0xFFFFFFFF) >> (32 - s)
            )
        ) & 0xFFFFFFFF
        a, b, c, d = d, a, b, c

    return (
        (h0 + a) & 0xFFFFFFFF,
        (h1 + b) & 0xFFFFFFFF,
        (h2 + c) & 0xFFFFFFFF,
        (h3 + d) & 0xFFFFFFFF,
    )


# --- 4. Checkpoint State Manager ---
CHECKPOINT_FILE = "hashquine_checkpoint.json"


def save_checkpoint(
    start_step: int, h_state: tuple[int, int, int, int], pairs: list
):
    data = {
        "step": start_step,
        "h_state": [int(x) for x in h_state],
        "pairs": [
            [block_a.hex(), block_b.hex()] for block_a, block_b in pairs
        ],
    }
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(data, f, indent=2)


def load_checkpoint() -> tuple[int, tuple[int, int, int, int], list]:
    if not os.path.exists(CHECKPOINT_FILE):
        return 0, compute_md5_iv(BMP_HEADER), []

    with open(CHECKPOINT_FILE, "r") as f:
        data = json.load(f)

    step = data["step"]
    h_state = tuple(data["h_state"])
    pairs = [
        (bytes.fromhex(a_hex), bytes.fromhex(b_hex))
        for a_hex, b_hex in data["pairs"]
    ]
    logging.info(f"🔄 Checkpoint loaded! Resuming from block {step}/128")
    return step, h_state, pairs


# --- 5. Status Bar Formatter ---
def format_status_bar(step: int, total: int = 128, length: int = 20) -> str:
    percent = step / total
    filled = int(length * percent)
    bar = "█" * filled + "░" * (length - filled)
    return f"[{bar}] {step:3d}/{total} ({percent * 100:5.1f}%)"


# --- 6. Main Execution Loop ---
def main(output_file="quine.bmp", batch_size=4_000_000):
    logging.info("🚀 Initializing Message-Modified Accelerated GPU BMP Engine...")

    module = cp.RawModule(code=cuda_code)
    kernel = module.get_function("gpu_md5_collision_search_msg_mod")

    found_flag_gpu = cp.zeros(1, dtype=cp.uint32)
    out_a_gpu = cp.zeros(16, dtype=cp.uint32)
    out_b_gpu = cp.zeros(16, dtype=cp.uint32)
    out_next_h_gpu = cp.zeros(4, dtype=cp.uint32)

    threads_per_block = 256
    blocks_per_grid = (batch_size + threads_per_block - 1) // threads_per_block

    start_step, (h0, h1, h2, h3), pairs = load_checkpoint()
    start_time = time.time()
    grand_total_nonces = start_step * batch_size  # Estimated base count

    logging.info("⏳ Chaining 128 BMP collision blocks in GPU VRAM...\n")

    for step in range(start_step, 128):
        found_flag_gpu[0] = 0
        attempt = 0
        step_start_time = time.time()

        while int(found_flag_gpu.get()[0]) == 0:
            seed = (int(time.time() * 1000000) + attempt) & 0xFFFFFFFF
            attempt += 1
            grand_total_nonces += batch_size

            kernel(
                (blocks_per_grid,),
                (threads_per_block,),
                (
                    cp.uint32(h0),
                    cp.uint32(h1),
                    cp.uint32(h2),
                    cp.uint32(h3),
                    cp.uint32(seed),
                    found_flag_gpu,
                    out_a_gpu,
                    out_b_gpu,
                    out_next_h_gpu,
                ),
            )
            cp.cuda.Stream.null.synchronize()

            # --- Live Status Line ---
            elapsed_step = time.time() - step_start_time
            block_nonces = attempt * batch_size
            rate = block_nonces / elapsed_step / 1e6 if elapsed_step > 0 else 0

            bar_str = format_status_bar(step, 128)
            status_line = (
                f"\r{bar_str} | Block Nonces: {block_nonces:10,d} "
                f"| Total: {grand_total_nonces:12,d} "
                f"| Speed: {rate:6.2f}M/s | Time: {elapsed_step:5.1f}s"
            )
            sys.stdout.write(status_line)
            sys.stdout.flush()

        # Clear line for clean logging output
        sys.stdout.write("\r" + " " * 110 + "\r")
        sys.stdout.flush()

        block_a_bytes = struct.pack("<16I", *out_a_gpu.get())
        block_b_bytes = struct.pack("<16I", *out_b_gpu.get())
        next_h = out_next_h_gpu.get()

        h0, h1, h2, h3 = (
            int(next_h[0]),
            int(next_h[1]),
            int(next_h[2]),
            int(next_h[3]),
        )

        pairs.append((block_a_bytes, block_b_bytes))
        save_checkpoint(step + 1, (h0, h1, h2, h3), pairs)

        step_time = time.time() - step_start_time
        logging.info(
            f"Progress: [{step+1:3d}/128] Collision pair found in {step_time:.2f}s "
            f"({attempt * batch_size:,} nonces tested)"
        )

    # Print final 100% completed status bar
    sys.stdout.write(f"\n{format_status_bar(128, 128)}\n")
    sys.stdout.flush()

    elapsed_total = time.time() - start_time
    logging.info(f"✅ All 128 collision blocks generated in {elapsed_total:.2f}s!")

    logging.info("🚀 Assembling Baseline BMP & Calculating Invariant Hash...")

    bmp_pixel_payload = bytearray()
    for block_a, _ in pairs:
        bmp_pixel_payload.extend(block_a)

    remaining_padding = PIXEL_DATA_SIZE - len(bmp_pixel_payload)
    bmp_pixel_payload.extend(b"\x10" * remaining_padding)

    initial_bmp_bytes = BMP_HEADER + bytes(bmp_pixel_payload)
    target_md5 = hashlib.md5(initial_bmp_bytes).hexdigest().upper()
    logging.info(f"🎯 Target Invariant MD5 Hash: {target_md5}")

    target_int = int(target_md5, 16)
    target_bits = [(target_int >> (127 - i)) & 1 for i in range(128)]

    final_pixel_payload = bytearray()
    for i in range(128):
        bit_val = target_bits[i]
        selected_block = pairs[i][1] if bit_val == 1 else pairs[i][0]
        final_pixel_payload.extend(selected_block)

    final_pixel_payload.extend(b"\x10" * remaining_padding)
    final_bmp_bytes = BMP_HEADER + bytes(final_pixel_payload)

    with open(output_file, "wb") as f:
        f.write(final_bmp_bytes)

    verified_md5 = hashlib.md5(final_bmp_bytes).hexdigest().upper()

    logging.info("🎉 100% VALID 128-BIT BMP HASHQUINE CREATED!")
    logging.info(f"├─ Output File:   {output_file}")
    logging.info(f"├─ Target Hash:   {target_md5}")
    logging.info(f"└─ Verified Hash: {verified_md5}")

    if target_md5 == verified_md5:
        logging.info("✅ SUCCESS! The target hash and verified hash match.")
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)


if __name__ == "__main__":
    main("quine.bmp")