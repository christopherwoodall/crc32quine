import argparse
import hashlib
import json
import logging
import os
import platform
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cupy as cp


# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================

WIDTH = 128
HEIGHT = 43
ROW_BYTES = (WIDTH * 3 + 3) & ~3
PIXEL_DATA_SIZE = ROW_BYTES * HEIGHT
HEADER_SIZE = 64
FILE_SIZE = HEADER_SIZE + PIXEL_DATA_SIZE

PAIR_BYTES = 128
BLOCK_BYTES = 64
PAIR_COUNT = 128
PAYLOAD_BYTES = PAIR_COUNT * PAIR_BYTES
assert PAYLOAD_BYTES == 16_384
assert PIXEL_DATA_SIZE >= PAYLOAD_BYTES
assert FILE_SIZE == HEADER_SIZE + PIXEL_DATA_SIZE

CHECKPOINT_VERSION = 3
CHECKPOINT_FILE = "hashquine_checkpoint.json"
LOG_FILE = "hashquine_run.log"

DEFAULT_BATCH_SIZE = 262_144
DEFAULT_THREADS = 256
DEFAULT_OUTER = 16
DEFAULT_INNER = 128

# We deliberately keep CuPy/CUDA as the execution path. The CPU implementation
# below is only a reference verifier, not the search engine.


# ==============================================================================
# 1. LOGGING
# ==============================================================================

def configure_logging(log_file: str = LOG_FILE) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


# ==============================================================================
# 2. BMP HEADER
# ==============================================================================

def create_bmp_header() -> bytes:
    """
    Construct a 64-byte BMP header:
      - standard 54-byte BMP/DIB header
      - 10 bytes of padding
      - pixel data begins on an MD5 block boundary.
    """
    header = bytearray(54)
    header[0:2] = b"BM"
    header[2:6] = FILE_SIZE.to_bytes(4, "little")
    header[10:14] = HEADER_SIZE.to_bytes(4, "little")
    header[14:18] = (40).to_bytes(4, "little")
    header[18:22] = WIDTH.to_bytes(4, "little")
    header[22:26] = HEIGHT.to_bytes(4, "little")
    header[26:28] = (1).to_bytes(2, "little")
    header[28:30] = (24).to_bytes(2, "little")
    header[34:38] = PIXEL_DATA_SIZE.to_bytes(4, "little")
    result = bytes(header) + b"\x00" * (HEADER_SIZE - len(header))
    assert len(result) == HEADER_SIZE
    return result


BMP_HEADER = create_bmp_header()


# ==============================================================================
# 3. CUDA KERNELS
# ==============================================================================

# Notes:
# - Uses CuPy RawModule exactly as requested.
# - Uses deterministic xorshift streams.
# - Uses modular addition for the Wang message deltas.
# - Uses a small helper to avoid copying m[16] into m_prime[16] for every test.
# - The kernels still implement the user's original Q-state search strategy.
# - We intentionally do not claim the differential path is a proof; candidates
#   are checked independently by the CPU reference implementation.

cuda_code = r"""
#define U32(x) ((unsigned int)(x))

#define F(x, y, z) (((x) & (y)) | ((~(x)) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~(z))))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~(z))))

// CUDA funnel shifts. b is always in 0..31 for MD5.
#define ROTL(a, b) __funnelshift_l((a), (a), (b))
#define ROTR(a, b) __funnelshift_r((a), (a), (b))

#define FF(a, b, c, d, x, s, ac) \
    { (a) += F((b), (c), (d)) + (x) + (ac); (a) = ROTL((a), (s)); (a) += (b); }

#define GG(a, b, c, d, x, s, ac) \
    { (a) += G((b), (c), (d)) + (x) + (ac); (a) = ROTL((a), (s)); (a) += (b); }

#define HH(a, b, c, d, x, s, ac) \
    { (a) += H((b), (c), (d)) + (x) + (ac); (a) = ROTL((a), (s)); (a) += (b); }

#define II(a, b, c, d, x, s, ac) \
    { (a) += I((b), (c), (d)) + (x) + (ac); (a) = ROTL((a), (s)); (a) += (b); }

// Solve m for:
// q_new = q_curr + ROTL(q_prev3 + F(q_curr,q_prev1,q_prev2) + m + ac, s)
#define SOLVE_M(q_new, q_curr, q_prev1, q_prev2, q_prev3, s, ac) \
    (ROTR((q_new) - (q_curr), (s)) - (q_prev3) - \
     F((q_curr), (q_prev1), (q_prev2)) - (ac))

__device__ __forceinline__
unsigned int xorshift32(unsigned int* state)
{
    unsigned int x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

// Return the Wang-differential message word without materializing m_prime[16].
__device__ __forceinline__
unsigned int mp_word(const unsigned int* m, int i)
{
    if (i == 4)  return m[4]  + 0x80000000u;
    if (i == 11) return m[11] + 0x00008000u;
    if (i == 14) return m[14] + 0x80000000u;
    return m[i];
}

extern "C" __global__ __launch_bounds__(256, 2)
void gpu_md5_collision_block1_opt(
    unsigned int h0, unsigned int h1, unsigned int h2, unsigned int h3,
    unsigned long long nonce_base,
    unsigned int* __restrict__ found_flag,
    unsigned int* __restrict__ out_a,
    unsigned int* __restrict__ out_b,
    unsigned int* __restrict__ out_next_h
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total_threads =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    unsigned long long candidate =
        nonce_base + (unsigned long long)tid;

    if (candidate == 0ULL)
        candidate = 0x9E3779B97F4A7C15ULL;

    unsigned int rng =
        (unsigned int)(candidate ^ (candidate >> 32) ^ 0xA5A5A5A5u);

    if (rng == 0u)
        rng = 0xDEADBEEFu;

    // Each thread consumes a fixed number of independent search attempts.
    for (int outer = 0; outer < 16; ++outer) {
        if (atomicAdd(found_flag, 0u) != 0u)
            return;

        unsigned int m[16];

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            m[i] = xorshift32(&rng);

        unsigned int a = h0, b = h1, c = h2, d = h3;

        FF(a, b, c, d, m[0],  7, 0xd76aa478);
        FF(d, a, b, c, m[1], 12, 0xe8c7b756);
        FF(c, d, a, b, m[2], 17, 0x242070db);
        FF(b, c, d, a, m[3], 22, 0xc1bdceee);

        const unsigned int q1 = a;
        const unsigned int q2 = d;
        const unsigned int q3 = c;
        const unsigned int q4 = b;

        // Keep the original construction, including the q5 MSB steering.
        m[4] = xorshift32(&rng) & 0x7fffffffu;

        unsigned int q5 =
            q4 + ROTL(q1 + F(q4, q3, q2) + m[4] + 0xf57c0fafu, 7);

        if ((q5 & 0x80000000u) != 0u) {
            m[4] ^= 0x01000000u;
            q5 = q4 + ROTL(q1 + F(q4, q3, q2) + m[4] + 0xf57c0fafu, 7);
        }

        const unsigned int q6 =
            (xorshift32(&rng) & 0x7fffffffu) | (q5 & 0x80000000u);
        const unsigned int q7 =
            (xorshift32(&rng) & 0x7fffffffu) | (q6 & 0x80000000u);
        const unsigned int q8 =
            (xorshift32(&rng) & 0x7fffffffu) | (q7 & 0x80000000u);
        const unsigned int q9  = xorshift32(&rng) | 0x80000000u;
        const unsigned int q10 = xorshift32(&rng) | 0x80000080u;
        const unsigned int q11 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q12 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q13 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q14 = xorshift32(&rng) | 0x80000000u;

        m[5]  = SOLVE_M(q6,  q5,  q4,  q3,  q2,  12, 0x4787c62au);
        m[6]  = SOLVE_M(q7,  q6,  q5,  q4,  q3,  17, 0xa8304613u);
        m[7]  = SOLVE_M(q8,  q7,  q6,  q5,  q4,  22, 0xfd469501u);
        m[8]  = SOLVE_M(q9,  q8,  q7,  q6,  q5,   7, 0x698098d8u);
        m[9]  = SOLVE_M(q10, q9,  q8, q7, q6,  12, 0x8b44f7afu);
        m[10] = SOLVE_M(q11, q10,q9, q8, q7, 17, 0xffff5bb1u);
        m[11] = SOLVE_M(q12, q11,q10,q9, q8, 22, 0x895cd7beu);
        m[12] = SOLVE_M(q13, q12,q11,q10,q9,  7, 0x6b901122u);
        m[13] = SOLVE_M(q14, q13,q12,q11,q10, 12, 0xfd987193u);

        for (int inner = 0; inner < 128; ++inner) {
            if (atomicAdd(found_flag, 0u) != 0u)
                return;

            const unsigned int q15 = xorshift32(&rng) | 0x80000000u;
            const unsigned int q16 = xorshift32(&rng) | 0x80000000u;

            m[14] = SOLVE_M(q15, q14, q13, q12, q11, 17, 0xa679438eu);
            m[15] = SOLVE_M(q16, q15, q14, q13, q12, 22, 0x49b40821u);

            unsigned int a1 = q1, b1 = q4, c1 = q3, d1 = q2;
            unsigned int a2 = q1, b2 = q4, c2 = q3, d2 = q2;

            // Round 1
            FF(a1,b1,c1,d1,m[ 4], 7,0xf57c0fafu);
            FF(d1,a1,b1,c1,m[ 5],12,0x4787c62au);
            FF(c1,d1,a1,b1,m[ 6],17,0xa8304613u);
            FF(b1,c1,d1,a1,m[ 7],22,0xfd469501u);
            FF(a1,b1,c1,d1,m[ 8], 7,0x698098d8u);
            FF(d1,a1,b1,c1,m[ 9],12,0x8b44f7afu);
            FF(c1,d1,a1,b1,m[10],17,0xffff5bb1u);
            FF(b1,c1,d1,a1,m[11],22,0x895cd7beu);
            FF(a1,b1,c1,d1,m[12], 7,0x6b901122u);
            FF(d1,a1,b1,c1,m[13],12,0xfd987193u);
            FF(c1,d1,a1,b1,m[14],17,0xa679438eu);
            FF(b1,c1,d1,a1,m[15],22,0x49b40821u);

            FF(a2,b2,c2,d2,mp_word(m, 4), 7,0xf57c0fafu);
            FF(d2,a2,b2,c2,mp_word(m, 5),12,0x4787c62au);
            FF(c2,d2,a2,b2,mp_word(m, 6),17,0xa8304613u);
            FF(b2,c2,d2,a2,mp_word(m, 7),22,0xfd469501u);
            FF(a2,b2,c2,d2,mp_word(m, 8), 7,0x698098d8u);
            FF(d2,a2,b2,c2,mp_word(m, 9),12,0x8b44f7afu);
            FF(c2,d2,a2,b2,mp_word(m,10),17,0xffff5bb1u);
            FF(b2,c2,d2,a2,mp_word(m,11),22,0x895cd7beu);
            FF(a2,b2,c2,d2,mp_word(m,12), 7,0x6b901122u);
            FF(d2,a2,b2,c2,mp_word(m,13),12,0xfd987193u);
            FF(c2,d2,a2,b2,mp_word(m,14),17,0xa679438eu);
            FF(b2,c2,d2,a2,mp_word(m,15),22,0x49b40821u);

            // Round 2
            GG(a1,b1,c1,d1,m[ 1], 5,0xf61e2562u);
            GG(d1,a1,b1,c1,m[ 6], 9,0xc040b340u);
            GG(c1,d1,a1,b1,m[11],14,0x265e5a51u);
            GG(b1,c1,d1,a1,m[ 0],20,0xe9b6c7aau);
            GG(a1,b1,c1,d1,m[ 5], 5,0xd62f105du);
            GG(d1,a1,b1,c1,m[10], 9,0x02441453u);
            GG(c1,d1,a1,b1,m[15],14,0xd8a1e681u);
            GG(b1,c1,d1,a1,m[ 4],20,0xe7d3fbc8u);
            GG(a1,b1,c1,d1,m[ 9], 5,0x21e1cde6u);
            GG(d1,a1,b1,c1,m[14], 9,0xc33707d6u);
            GG(c1,d1,a1,b1,m[ 3],14,0xf4d50d87u);
            GG(b1,c1,d1,a1,m[ 8],20,0x455a14edu);
            GG(a1,b1,c1,d1,m[13], 5,0xa9e3e905u);
            GG(d1,a1,b1,c1,m[ 2], 9,0xfcefa3f8u);
            GG(c1,d1,a1,b1,m[ 7],14,0x676f02d9u);
            GG(b1,c1,d1,a1,m[12],20,0x8d2a4c8au);

            GG(a2,b2,c2,d2,mp_word(m, 1), 5,0xf61e2562u);
            GG(d2,a2,b2,c2,mp_word(m, 6), 9,0xc040b340u);
            GG(c2,d2,a2,b2,mp_word(m,11),14,0x265e5a51u);
            GG(b2,c2,d2,a2,mp_word(m, 0),20,0xe9b6c7aau);
            GG(a2,b2,c2,d2,mp_word(m, 5), 5,0xd62f105du);
            GG(d2,a2,b2,c2,mp_word(m,10), 9,0x02441453u);
            GG(c2,d2,a2,b2,mp_word(m,15),14,0xd8a1e681u);
            GG(b2,c2,d2,a2,mp_word(m, 4),20,0xe7d3fbc8u);
            GG(a2,b2,c2,d2,mp_word(m, 9), 5,0x21e1cde6u);
            GG(d2,a2,b2,c2,mp_word(m,14), 9,0xc33707d6u);
            GG(c2,d2,a2,b2,mp_word(m, 3),14,0xf4d50d87u);
            GG(b2,c2,d2,a2,mp_word(m, 8),20,0x455a14edu);
            GG(a2,b2,c2,d2,mp_word(m,13), 5,0xa9e3e905u);
            GG(d2,a2,b2,c2,mp_word(m, 2), 9,0xfcefa3f8u);
            GG(c2,d2,a2,b2,mp_word(m, 7),14,0x676f02d9u);
            GG(b2,c2,d2,a2,mp_word(m,12),20,0x8d2a4c8au);

            // Preserve the original cheap filter.
            if ((((a1 ^ a2) | (b1 ^ b2) | (c1 ^ c2) | (d1 ^ d2))
                 & 0x0000ffffu) != 0u)
                continue;

            // Round 3
            HH(a1,b1,c1,d1,m[ 5], 4,0xfffa3942u);
            HH(d1,a1,b1,c1,m[ 8],11,0x8771f681u);
            HH(c1,d1,a1,b1,m[11],16,0x6d9d6122u);
            HH(b1,c1,d1,a1,m[14],23,0xfde5380cu);
            HH(a1,b1,c1,d1,m[ 1], 4,0xa4beea44u);
            HH(d1,a1,b1,c1,m[ 4],11,0x4bdecfa9u);
            HH(c1,d1,a1,b1,m[ 7],16,0xf6bb4b60u);
            HH(b1,c1,d1,a1,m[10],23,0xbebfbc70u);
            HH(a1,b1,c1,d1,m[13], 4,0x289b7ec6u);
            HH(d1,a1,b1,c1,m[ 0],11,0xeaa127fau);
            HH(c1,d1,a1,b1,m[ 3],16,0xd4ef3085u);
            HH(b1,c1,d1,a1,m[ 6],23,0x04881d05u);
            HH(a1,b1,c1,d1,m[ 9], 4,0xd9d4d039u);
            HH(d1,a1,b1,c1,m[12],11,0xe6db99e5u);
            HH(c1,d1,a1,b1,m[15],16,0x1fa27cf8u);
            HH(b1,c1,d1,a1,m[ 2],23,0xc4ac5665u);

            HH(a2,b2,c2,d2,mp_word(m, 5), 4,0xfffa3942u);
            HH(d2,a2,b2,c2,mp_word(m, 8),11,0x8771f681u);
            HH(c2,d2,a2,b2,mp_word(m,11),16,0x6d9d6122u);
            HH(b2,c2,d2,a2,mp_word(m,14),23,0xfde5380cu);
            HH(a2,b2,c2,d2,mp_word(m, 1), 4,0xa4beea44u);
            HH(d2,a2,b2,c2,mp_word(m, 4),11,0x4bdecfa9u);
            HH(c2,d2,a2,b2,mp_word(m, 7),16,0xf6bb4b60u);
            HH(b2,c2,d2,a2,mp_word(m,10),23,0xbebfbc70u);
            HH(a2,b2,c2,d2,mp_word(m,13), 4,0x289b7ec6u);
            HH(d2,a2,b2,c2,mp_word(m, 0),11,0xeaa127fau);
            HH(c2,d2,a2,b2,mp_word(m, 3),16,0xd4ef3085u);
            HH(b2,c2,d2,a2,mp_word(m, 6),23,0x04881d05u);
            HH(a2,b2,c2,d2,mp_word(m, 9), 4,0xd9d4d039u);
            HH(d2,a2,b2,c2,mp_word(m,12),11,0xe6db99e5u);
            HH(c2,d2,a2,b2,mp_word(m,15),16,0x1fa27cf8u);
            HH(b2,c2,d2,a2,mp_word(m, 2),23,0xc4ac5665u);

            // Round 4
            II(a1,b1,c1,d1,m[ 0], 6,0xf4292244u);
            II(d1,a1,b1,c1,m[ 7],10,0x432aff97u);
            II(c1,d1,a1,b1,m[14],15,0xab9423a7u);
            II(b1,c1,d1,a1,m[ 5],21,0xfc93a039u);
            II(a1,b1,c1,d1,m[12], 6,0x655b59c3u);
            II(d1,a1,b1,c1,m[ 3],10,0x8f0ccc92u);
            II(c1,d1,a1,b1,m[10],15,0xffeff47du);
            II(b1,c1,d1,a1,m[ 1],21,0x85845dd1u);
            II(a1,b1,c1,d1,m[ 8], 6,0x6fa87e4fu);
            II(d1,a1,b1,c1,m[15],10,0xfe2ce6e0u);
            II(c1,d1,a1,b1,m[ 6],15,0xa3014314u);
            II(b1,c1,d1,a1,m[13],21,0x4e0811a1u);
            II(a1,b1,c1,d1,m[ 4], 6,0xf7537e82u);
            II(d1,a1,b1,c1,m[11],10,0xbd3af235u);
            II(c1,d1,a1,b1,m[ 2],15,0x2ad7d2bbu);
            II(b1,c1,d1,a1,m[ 9],21,0xeb86d391u);

            II(a2,b2,c2,d2,mp_word(m, 0), 6,0xf4292244u);
            II(d2,a2,b2,c2,mp_word(m, 7),10,0x432aff97u);
            II(c2,d2,a2,b2,mp_word(m,14),15,0xab9423a7u);
            II(b2,c2,d2,a2,mp_word(m, 5),21,0xfc93a039u);
            II(a2,b2,c2,d2,mp_word(m,12), 6,0x655b59c3u);
            II(d2,a2,b2,c2,mp_word(m, 3),10,0x8f0ccc92u);
            II(c2,d2,a2,b2,mp_word(m,10),15,0xffeff47du);
            II(b2,c2,d2,a2,mp_word(m, 1),21,0x85845dd1u);
            II(a2,b2,c2,d2,mp_word(m, 8), 6,0x6fa87e4fu);
            II(d2,a2,b2,c2,mp_word(m,15),10,0xfe2ce6e0u);
            II(c2,d2,a2,b2,mp_word(m, 6),15,0xa3014314u);
            II(b2,c2,d2,a2,mp_word(m,13),21,0x4e0811a1u);
            II(a2,b2,c2,d2,mp_word(m, 4), 6,0xf7537e82u);
            II(d2,a2,b2,c2,mp_word(m,11),10,0xbd3af235u);
            II(c2,d2,a2,b2,mp_word(m, 2),15,0x2ad7d2bbu);
            II(b2,c2,d2,a2,mp_word(m, 9),21,0xeb86d391u);

            a1 += h0; b1 += h1; c1 += h2; d1 += h3;
            a2 += h0; b2 += h1; c2 += h2; d2 += h3;

            if ((a2 - a1 == 0x80000000u) &&
                (b2 - b1 == 0x82000000u) &&
                (c2 - c1 == 0x82000000u) &&
                (d2 - d1 == 0x82000000u)) {

                if (atomicExch(found_flag, 1u) == 0u) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        out_a[i] = m[i];
                        out_b[i] = mp_word(m, i);
                    }

                    out_next_h[0] = a1;
                    out_next_h[1] = b1;
                    out_next_h[2] = c1;
                    out_next_h[3] = d1;
                }
                return;
            }
        }

        candidate += total_threads;
        rng ^= (unsigned int)(candidate ^ (candidate >> 32));
        if (rng == 0u)
            rng = 0xDEADBEEFu;
    }
}


extern "C" __global__ __launch_bounds__(256, 2)
void gpu_md5_collision_block2_opt(
    unsigned int h0, unsigned int h1, unsigned int h2, unsigned int h3,
    unsigned long long nonce_base,
    unsigned int* __restrict__ found_flag,
    unsigned int* __restrict__ out_a,
    unsigned int* __restrict__ out_b,
    unsigned int* __restrict__ out_next_h
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total_threads =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    unsigned long long candidate =
        nonce_base + (unsigned long long)tid;

    if (candidate == 0ULL)
        candidate = 0xD1B54A32D192ED03ULL;

    unsigned int rng =
        (unsigned int)(candidate ^ (candidate >> 32) ^ 0xC3C3C3C3u);

    if (rng == 0u)
        rng = 0xA5A5A5A5u;

    for (int outer = 0; outer < 16; ++outer) {
        if (atomicAdd(found_flag, 0u) != 0u)
            return;

        unsigned int m[16];

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            m[i] = xorshift32(&rng);

        unsigned int a = h0, b = h1, c = h2, d = h3;

        FF(a,b,c,d,m[0], 7,0xd76aa478u);
        FF(d,a,b,c,m[1],12,0xe8c7b756u);
        FF(c,d,a,b,m[2],17,0x242070dbu);
        FF(b,c,d,a,m[3],22,0xc1bdceeeu);

        const unsigned int q1 = a;
        const unsigned int q2 = d;
        const unsigned int q3 = c;
        const unsigned int q4 = b;

        unsigned int a_p = h0 + 0x80000000u;
        unsigned int b_p = h1 + 0x82000000u;
        unsigned int c_p = h2 + 0x82000000u;
        unsigned int d_p = h3 + 0x82000000u;

        FF(a_p,b_p,c_p,d_p,m[0],7,0xd76aa478u);
        FF(d_p,a_p,b_p,c_p,m[1],12,0xe8c7b756u);
        FF(c_p,d_p,a_p,b_p,m[2],17,0x242070dbu);
        FF(b_p,c_p,d_p,a_p,m[3],22,0xc1bdceeeu);

        const unsigned int q1_p = a_p;
        const unsigned int q2_p = d_p;
        const unsigned int q3_p = c_p;
        const unsigned int q4_p = b_p;

        m[4] = xorshift32(&rng) & 0x7fffffffu;

        unsigned int q5 =
            q4 + ROTL(q1 + F(q4,q3,q2) + m[4] + 0xf57c0fafu,7);

        if ((q5 & 0x80000000u) != 0u) {
            m[4] ^= 0x01000000u;
            q5 = q4 + ROTL(q1 + F(q4,q3,q2) + m[4] + 0xf57c0fafu,7);
        }

        const unsigned int q6 =
            (xorshift32(&rng) & 0x7fffffffu) | (q5 & 0x80000000u);
        const unsigned int q7 =
            (xorshift32(&rng) & 0x7fffffffu) | (q6 & 0x80000000u);
        const unsigned int q8 =
            (xorshift32(&rng) & 0x7fffffffu) | (q7 & 0x80000000u);
        const unsigned int q9  = xorshift32(&rng) | 0x80000000u;
        const unsigned int q10 = xorshift32(&rng) | 0x80000080u;
        const unsigned int q11 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q12 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q13 = xorshift32(&rng) | 0x80000000u;
        const unsigned int q14 = xorshift32(&rng) | 0x80000000u;

        m[5]  = SOLVE_M(q6, q5,q4,q3,q2,12,0x4787c62au);
        m[6]  = SOLVE_M(q7, q6,q5,q4,q3,17,0xa8304613u);
        m[7]  = SOLVE_M(q8, q7,q6,q5,q4,22,0xfd469501u);
        m[8]  = SOLVE_M(q9,q8,q7,q6,q5,7,0x698098d8u);
        m[9]  = SOLVE_M(q10,q9,q8,q7,q6,12,0x8b44f7afu);
        m[10] = SOLVE_M(q11,q10,q9,q8,q7,17,0xffff5bb1u);
        m[11] = SOLVE_M(q12,q11,q10,q9,q8,22,0x895cd7beu);
        m[12] = SOLVE_M(q13,q12,q11,q10,q9,7,0x6b901122u);
        m[13] = SOLVE_M(q14,q13,q12,q11,q10,12,0xfd987193u);

        for (int inner = 0; inner < 128; ++inner) {
            if (atomicAdd(found_flag, 0u) != 0u)
                return;

            const unsigned int q15 = xorshift32(&rng) | 0x80000000u;
            const unsigned int q16 = xorshift32(&rng) | 0x80000000u;

            m[14] = SOLVE_M(q15,q14,q13,q12,q11,17,0xa679438eu);
            m[15] = SOLVE_M(q16,q15,q14,q13,q12,22,0x49b40821u);

            unsigned int a1=q1,b1=q4,c1=q3,d1=q2;
            unsigned int a2=q1_p,b2=q4_p,c2=q3_p,d2=q2_p;

            // Round 1
            FF(a1,b1,c1,d1,m[ 4],7,0xf57c0fafu);
            FF(d1,a1,b1,c1,m[ 5],12,0x4787c62au);
            FF(c1,d1,a1,b1,m[ 6],17,0xa8304613u);
            FF(b1,c1,d1,a1,m[ 7],22,0xfd469501u);
            FF(a1,b1,c1,d1,m[ 8],7,0x698098d8u);
            FF(d1,a1,b1,c1,m[ 9],12,0x8b44f7afu);
            FF(c1,d1,a1,b1,m[10],17,0xffff5bb1u);
            FF(b1,c1,d1,a1,m[11],22,0x895cd7beu);
            FF(a1,b1,c1,d1,m[12],7,0x6b901122u);
            FF(d1,a1,b1,c1,m[13],12,0xfd987193u);
            FF(c1,d1,a1,b1,m[14],17,0xa679438eu);
            FF(b1,c1,d1,a1,m[15],22,0x49b40821u);

            FF(a2,b2,c2,d2,mp_word(m,4),7,0xf57c0fafu);
            FF(d2,a2,b2,c2,mp_word(m,5),12,0x4787c62au);
            FF(c2,d2,a2,b2,mp_word(m,6),17,0xa8304613u);
            FF(b2,c2,d2,a2,mp_word(m,7),22,0xfd469501u);
            FF(a2,b2,c2,d2,mp_word(m,8),7,0x698098d8u);
            FF(d2,a2,b2,c2,mp_word(m,9),12,0x8b44f7afu);
            FF(c2,d2,a2,b2,mp_word(m,10),17,0xffff5bb1u);
            FF(b2,c2,d2,a2,mp_word(m,11),22,0x895cd7beu);
            FF(a2,b2,c2,d2,mp_word(m,12),7,0x6b901122u);
            FF(d2,a2,b2,c2,mp_word(m,13),12,0xfd987193u);
            FF(c2,d2,a2,b2,mp_word(m,14),17,0xa679438eu);
            FF(b2,c2,d2,a2,mp_word(m,15),22,0x49b40821u);

            // Round 2
            GG(a1,b1,c1,d1,m[1],5,0xf61e2562u);
            GG(d1,a1,b1,c1,m[6],9,0xc040b340u);
            GG(c1,d1,a1,b1,m[11],14,0x265e5a51u);
            GG(b1,c1,d1,a1,m[0],20,0xe9b6c7aau);
            GG(a1,b1,c1,d1,m[5],5,0xd62f105du);
            GG(d1,a1,b1,c1,m[10],9,0x02441453u);
            GG(c1,d1,a1,b1,m[15],14,0xd8a1e681u);
            GG(b1,c1,d1,a1,m[4],20,0xe7d3fbc8u);
            GG(a1,b1,c1,d1,m[9],5,0x21e1cde6u);
            GG(d1,a1,b1,c1,m[14],9,0xc33707d6u);
            GG(c1,d1,a1,b1,m[3],14,0xf4d50d87u);
            GG(b1,c1,d1,a1,m[8],20,0x455a14edu);
            GG(a1,b1,c1,d1,m[13],5,0xa9e3e905u);
            GG(d1,a1,b1,c1,m[2],9,0xfcefa3f8u);
            GG(c1,d1,a1,b1,m[7],14,0x676f02d9u);
            GG(b1,c1,d1,a1,m[12],20,0x8d2a4c8au);

            GG(a2,b2,c2,d2,mp_word(m,1),5,0xf61e2562u);
            GG(d2,a2,b2,c2,mp_word(m,6),9,0xc040b340u);
            GG(c2,d2,a2,b2,mp_word(m,11),14,0x265e5a51u);
            GG(b2,c2,d2,a2,mp_word(m,0),20,0xe9b6c7aau);
            GG(a2,b2,c2,d2,mp_word(m,5),5,0xd62f105du);
            GG(d2,a2,b2,c2,mp_word(m,10),9,0x02441453u);
            GG(c2,d2,a2,b2,mp_word(m,15),14,0xd8a1e681u);
            GG(b2,c2,d2,a2,mp_word(m,4),20,0xe7d3fbc8u);
            GG(a2,b2,c2,d2,mp_word(m,9),5,0x21e1cde6u);
            GG(d2,a2,b2,c2,mp_word(m,14),9,0xc33707d6u);
            GG(c2,d2,a2,b2,mp_word(m,3),14,0xf4d50d87u);
            GG(b2,c2,d2,a2,mp_word(m,8),20,0x455a14edu);
            GG(a2,b2,c2,d2,mp_word(m,13),5,0xa9e3e905u);
            GG(d2,a2,b2,c2,mp_word(m,2),9,0xfcefa3f8u);
            GG(c2,d2,a2,b2,mp_word(m,7),14,0x676f02d9u);
            GG(b2,c2,d2,a2,mp_word(m,12),20,0x8d2a4c8au);

            // Round 3
            HH(a1,b1,c1,d1,m[5],4,0xfffa3942u);
            HH(d1,a1,b1,c1,m[8],11,0x8771f681u);
            HH(c1,d1,a1,b1,m[11],16,0x6d9d6122u);
            HH(b1,c1,d1,a1,m[14],23,0xfde5380cu);
            HH(a1,b1,c1,d1,m[1],4,0xa4beea44u);
            HH(d1,a1,b1,c1,m[4],11,0x4bdecfa9u);
            HH(c1,d1,a1,b1,m[7],16,0xf6bb4b60u);
            HH(b1,c1,d1,a1,m[10],23,0xbebfbc70u);
            HH(a1,b1,c1,d1,m[13],4,0x289b7ec6u);
            HH(d1,a1,b1,c1,m[0],11,0xeaa127fau);
            HH(c1,d1,a1,b1,m[3],16,0xd4ef3085u);
            HH(b1,c1,d1,a1,m[6],23,0x04881d05u);
            HH(a1,b1,c1,d1,m[9],4,0xd9d4d039u);
            HH(d1,a1,b1,c1,m[12],11,0xe6db99e5u);
            HH(c1,d1,a1,b1,m[15],16,0x1fa27cf8u);
            HH(b1,c1,d1,a1,m[2],23,0xc4ac5665u);

            HH(a2,b2,c2,d2,mp_word(m,5),4,0xfffa3942u);
            HH(d2,a2,b2,c2,mp_word(m,8),11,0x8771f681u);
            HH(c2,d2,a2,b2,mp_word(m,11),16,0x6d9d6122u);
            HH(b2,c2,d2,a2,mp_word(m,14),23,0xfde5380cu);
            HH(a2,b2,c2,d2,mp_word(m,1),4,0xa4beea44u);
            HH(d2,a2,b2,c2,mp_word(m,4),11,0x4bdecfa9u);
            HH(c2,d2,a2,b2,mp_word(m,7),16,0xf6bb4b60u);
            HH(b2,c2,d2,a2,mp_word(m,10),23,0xbebfbc70u);
            HH(a2,b2,c2,d2,mp_word(m,13),4,0x289b7ec6u);
            HH(d2,a2,b2,c2,mp_word(m,0),11,0xeaa127fau);
            HH(c2,d2,a2,b2,mp_word(m,3),16,0xd4ef3085u);
            HH(b2,c2,d2,a2,mp_word(m,6),23,0x04881d05u);
            HH(a2,b2,c2,d2,mp_word(m,9),4,0xd9d4d039u);
            HH(d2,a2,b2,c2,mp_word(m,12),11,0xe6db99e5u);
            HH(c2,d2,a2,b2,mp_word(m,15),16,0x1fa27cf8u);
            HH(b2,c2,d2,a2,mp_word(m,2),23,0xc4ac5665u);

            // Round 4
            II(a1,b1,c1,d1,m[0],6,0xf4292244u);
            II(d1,a1,b1,c1,m[7],10,0x432aff97u);
            II(c1,d1,a1,b1,m[14],15,0xab9423a7u);
            II(b1,c1,d1,a1,m[5],21,0xfc93a039u);
            II(a1,b1,c1,d1,m[12],6,0x655b59c3u);
            II(d1,a1,b1,c1,m[3],10,0x8f0ccc92u);
            II(c1,d1,a1,b1,m[10],15,0xffeff47du);
            II(b1,c1,d1,a1,m[1],21,0x85845dd1u);
            II(a1,b1,c1,d1,m[8],6,0x6fa87e4fu);
            II(d1,a1,b1,c1,m[15],10,0xfe2ce6e0u);
            II(c1,d1,a1,b1,m[6],15,0xa3014314u);
            II(b1,c1,d1,a1,m[13],21,0x4e0811a1u);
            II(a1,b1,c1,d1,m[4],6,0xf7537e82u);
            II(d1,a1,b1,c1,m[11],10,0xbd3af235u);
            II(c1,d1,a1,b1,m[2],15,0x2ad7d2bbu);
            II(b1,c1,d1,a1,m[9],21,0xeb86d391u);

            II(a2,b2,c2,d2,mp_word(m,0),6,0xf4292244u);
            II(d2,a2,b2,c2,mp_word(m,7),10,0x432aff97u);
            II(c2,d2,a2,b2,mp_word(m,14),15,0xab9423a7u);
            II(b2,c2,d2,a2,mp_word(m,5),21,0xfc93a039u);
            II(a2,b2,c2,d2,mp_word(m,12),6,0x655b59c3u);
            II(d2,a2,b2,c2,mp_word(m,3),10,0x8f0ccc92u);
            II(c2,d2,a2,b2,mp_word(m,10),15,0xffeff47du);
            II(b2,c2,d2,a2,mp_word(m,1),21,0x85845dd1u);
            II(a2,b2,c2,d2,mp_word(m,8),6,0x6fa87e4fu);
            II(d2,a2,b2,c2,mp_word(m,15),10,0xfe2ce6e0u);
            II(c2,d2,a2,b2,mp_word(m,6),15,0xa3014314u);
            II(b2,c2,d2,a2,mp_word(m,13),21,0x4e0811a1u);
            II(a2,b2,c2,d2,mp_word(m,4),6,0xf7537e82u);
            II(d2,a2,b2,c2,mp_word(m,11),10,0xbd3af235u);
            II(c2,d2,a2,b2,mp_word(m,2),15,0x2ad7d2bbu);
            II(b2,c2,d2,a2,mp_word(m,9),21,0xeb86d391u);

            // The starting IHV for path 2 is deliberately offset by the
            // Block-1 differential. We want the output IHVs to converge.
            a1 += h0; b1 += h1; c1 += h2; d1 += h3;
            a2 += h0 + 0x80000000u;
            b2 += h1 + 0x82000000u;
            c2 += h2 + 0x82000000u;
            d2 += h3 + 0x82000000u;

            if (a1 == a2 && b1 == b2 && c1 == c2 && d1 == d2) {
                if (atomicExch(found_flag, 1u) == 0u) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        out_a[i] = m[i];
                        out_b[i] = mp_word(m, i);
                    }

                    out_next_h[0] = a1;
                    out_next_h[1] = b1;
                    out_next_h[2] = c1;
                    out_next_h[3] = d1;
                }
                return;
            }
        }

        candidate += total_threads;
        rng ^= (unsigned int)(candidate ^ (candidate >> 32));
        if (rng == 0u)
            rng = 0xDEADBEEFu;
    }
}
"""


# ==============================================================================
# 4. CPU MD5 REFERENCE
# ==============================================================================

MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)


def _rotl32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


def md5_compress_block(
    block: bytes,
    state: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    if len(block) != BLOCK_BYTES:
        raise ValueError(f"Expected 64-byte block, got {len(block)}")

    h0, h1, h2, h3 = (x & 0xFFFFFFFF for x in state)
    words = struct.unpack("<16I", block)
    a, b, c, d = h0, h1, h2, h3

    def f(x, y, z):
        return ((x & y) | ((~x) & z)) & 0xFFFFFFFF

    def g(x, y, z):
        return ((x & z) | (y & (~z))) & 0xFFFFFFFF

    def h(x, y, z):
        return (x ^ y ^ z) & 0xFFFFFFFF

    def i(x, y, z):
        return (y ^ (x | (~z))) & 0xFFFFFFFF

    rounds = (
        (
            f,
            (
                (0, 7, 0xD76AA478), (1, 12, 0xE8C7B756),
                (2, 17, 0x242070DB), (3, 22, 0xC1BDCEEE),
                (4, 7, 0xF57C0FAF), (5, 12, 0x4787C62A),
                (6, 17, 0xA8304613), (7, 22, 0xFD469501),
                (8, 7, 0x698098D8), (9, 12, 0x8B44F7AF),
                (10, 17, 0xFFFF5BB1), (11, 22, 0x895CD7BE),
                (12, 7, 0x6B901122), (13, 12, 0xFD987193),
                (14, 17, 0xA679438E), (15, 22, 0x49B40821),
            ),
        ),
        (
            g,
            (
                (1, 5, 0xF61E2562), (6, 9, 0xC040B340),
                (11, 14, 0x265E5A51), (0, 20, 0xE9B6C7AA),
                (5, 5, 0xD62F105D), (10, 9, 0x02441453),
                (15, 14, 0xD8A1E681), (4, 20, 0xE7D3FBC8),
                (9, 5, 0x21E1CDE6), (14, 9, 0xC33707D6),
                (3, 14, 0xF4D50D87), (8, 20, 0x455A14ED),
                (13, 5, 0xA9E3E905), (2, 9, 0xFCEFA3F8),
                (7, 14, 0x676F02D9), (12, 20, 0x8D2A4C8A),
            ),
        ),
        (
            h,
            (
                (5, 4, 0xFFFA3942), (8, 11, 0x8771F681),
                (11, 16, 0x6D9D6122), (14, 23, 0xFDE5380C),
                (1, 4, 0xA4BEEA44), (4, 11, 0x4BDECFA9),
                (7, 16, 0xF6BB4B60), (10, 23, 0xBEBFBC70),
                (13, 4, 0x289B7EC6), (0, 11, 0xEAA127FA),
                (3, 16, 0xD4EF3085), (6, 23, 0x04881D05),
                (9, 4, 0xD9D4D039), (12, 11, 0xE6DB99E5),
                (15, 16, 0x1FA27CF8), (2, 23, 0xC4AC5665),
            ),
        ),
        (
            i,
            (
                (0, 6, 0xF4292244), (7, 10, 0x432AFF97),
                (14, 15, 0xAB9423A7), (5, 21, 0xFC93A039),
                (12, 6, 0x655B59C3), (3, 10, 0x8F0CCC92),
                (10, 15, 0xFFEFF47D), (1, 21, 0x85845DD1),
                (8, 6, 0x6FA87E4F), (15, 10, 0xFE2CE6E0),
                (6, 15, 0xA3014314), (13, 21, 0x4E0811A1),
                (4, 6, 0xF7537E82), (11, 10, 0xBD3AF235),
                (2, 15, 0x2AD7D2BB), (9, 21, 0xEB86D391),
            ),
        ),
    )

    for func, ops in rounds:
        for word_index, shift, ac in ops:
            a = (
                b
                + _rotl32(
                    a + func(b, c, d) + words[word_index] + ac,
                    shift,
                )
            ) & 0xFFFFFFFF
            a, b, c, d = d, a, b, c

    return (
        (h0 + a) & 0xFFFFFFFF,
        (h1 + b) & 0xFFFFFFFF,
        (h2 + c) & 0xFFFFFFFF,
        (h3 + d) & 0xFFFFFFFF,
    )


def md5_iv_after_block(block: bytes) -> tuple[int, int, int, int]:
    return md5_compress_block(block, MD5_IV)


def verify_md5_reference() -> None:
    """
    Verify the reference compressor against hashlib on the special case where
    the message is exactly one 64-byte block.

    For a single 64-byte message, hashlib adds MD5 padding in later block(s), so
    we instead verify the internal first-block state indirectly using a known
    manually constructed message consisting of exactly one 64-byte prefix and
    the standard padding block.
    """
    prefix = bytes(range(64))
    state = md5_compress_block(prefix, MD5_IV)

    # Recreate MD5 for prefix from the compression state:
    # hashlib(prefix) must match when we continue compression with the proper
    # single 64-byte padding block.
    bit_length = len(prefix) * 8
    pad_block = b"\x80" + b"\x00" * 55 + struct.pack("<Q", bit_length)

    final_state = md5_compress_block(pad_block, state)
    digest = struct.pack("<4I", *final_state).hex()
    expected = hashlib.md5(prefix).hexdigest()

    if digest != expected:
        raise RuntimeError(
            f"CPU MD5 reference self-test failed: {digest} != {expected}"
        )


def verify_collision_pair(
    start_state: tuple[int, int, int, int],
    pair_a: bytes,
    pair_b: bytes,
) -> tuple[int, int, int, int]:
    if len(pair_a) != PAIR_BYTES or len(pair_b) != PAIR_BYTES:
        raise ValueError(
            f"Collision pairs must each be {PAIR_BYTES} bytes"
        )

    a1 = md5_compress_block(pair_a[:64], start_state)
    b1 = md5_compress_block(pair_b[:64], start_state)

    expected_delta = (
        0x80000000,
        0x82000000,
        0x82000000,
        0x82000000,
    )
    actual_delta = tuple(
        (b1[i] - a1[i]) & 0xFFFFFFFF for i in range(4)
    )
    if actual_delta != expected_delta:
        raise RuntimeError(
            "Block 1 differential mismatch: "
            f"expected={expected_delta!r} actual={actual_delta!r}"
        )

    a2 = md5_compress_block(pair_a[64:], a1)
    b2 = md5_compress_block(pair_b[64:], b1)

    if a2 != b2:
        raise RuntimeError(
            f"Block 2 collision mismatch: A={a2!r} B={b2!r}"
        )

    return a2


# ==============================================================================
# 5. CHECKPOINTS
# ==============================================================================

@dataclass
class Checkpoint:
    step: int
    state: tuple[int, int, int, int]
    pairs: list[tuple[bytes, bytes]]
    total_nonces: int
    nonce_cursor: int


def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(
    path: Path,
    checkpoint: Checkpoint,
) -> None:
    data = {
        "version": CHECKPOINT_VERSION,
        "step": checkpoint.step,
        "state": list(checkpoint.state),
        "pairs": [
            [a.hex(), b.hex()] for a, b in checkpoint.pairs
        ],
        "total_nonces": checkpoint.total_nonces,
        "nonce_cursor": checkpoint.nonce_cursor,
    }
    atomic_write_json(path, data)


def load_checkpoint(path: Path) -> Checkpoint:
    if not path.exists():
        return Checkpoint(
            step=0,
            state=md5_iv_after_block(BMP_HEADER),
            pairs=[],
            total_nonces=0,
            nonce_cursor=0,
        )

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Checkpoint is unreadable/corrupt: {path}"
        ) from exc

    if data.get("version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Checkpoint version {data.get('version')!r} is incompatible "
            f"with version {CHECKPOINT_VERSION}. "
            f"Move/delete {path} and restart."
        )

    step = int(data.get("step", -1))
    raw_state = data.get("state", [])
    raw_pairs = data.get("pairs", [])
    total_nonces = int(data.get("total_nonces", 0))
    nonce_cursor = int(data.get("nonce_cursor", 0))

    if not (0 <= step <= PAIR_COUNT):
        raise RuntimeError(f"Invalid checkpoint step: {step}")
    if len(raw_state) != 4:
        raise RuntimeError("Checkpoint state must contain four 32-bit words.")
    if len(raw_pairs) != step:
        raise RuntimeError(
            f"Checkpoint says step={step}, but contains {len(raw_pairs)} pairs."
        )
    if total_nonces < 0 or nonce_cursor < 0:
        raise RuntimeError("Checkpoint nonce counters cannot be negative.")

    recomputed_state = md5_iv_after_block(BMP_HEADER)
    pairs: list[tuple[bytes, bytes]] = []

    logging.info("🔍 Validating checkpoint collision chain...")

    for index, item in enumerate(raw_pairs, start=1):
        if not isinstance(item, list) or len(item) != 2:
            raise RuntimeError(f"Malformed collision pair at step {index}")

        try:
            pair_a = bytes.fromhex(item[0])
            pair_b = bytes.fromhex(item[1])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid hexadecimal collision pair at step {index}"
            ) from exc

        try:
            recomputed_state = verify_collision_pair(
                recomputed_state,
                pair_a,
                pair_b,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Checkpoint pair {index} failed verification: {exc}"
            ) from exc

        pairs.append((pair_a, pair_b))

    stored_state = tuple(int(x) & 0xFFFFFFFF for x in raw_state)
    if recomputed_state != stored_state:
        raise RuntimeError(
            "Checkpoint chaining-state mismatch: "
            f"stored={stored_state!r} recomputed={recomputed_state!r}"
        )

    logging.info(
        f"✅ Checkpoint verified: {step}/{PAIR_COUNT} pairs, "
        f"{total_nonces:,} accounted nonces"
    )

    return Checkpoint(
        step=step,
        state=stored_state,
        pairs=pairs,
        total_nonces=total_nonces,
        nonce_cursor=nonce_cursor,
    )


# ==============================================================================
# 6. GPU HELPERS
# ==============================================================================

def get_gpu_info() -> dict:
    device = cp.cuda.Device()
    attrs = device.attributes

    def attr(name: str, default=None):
        try:
            return attrs.get(name, default)
        except Exception:
            return default

    return {
        "device_id": device.id,
        "name": (
            cp.cuda.runtime.getDeviceProperties(device.id)["name"].decode(
                "utf-8", errors="replace"
            )
            if isinstance(
                cp.cuda.runtime.getDeviceProperties(device.id)["name"], bytes
            )
            else str(
                cp.cuda.runtime.getDeviceProperties(device.id)["name"]
            )
        ),
        "compute_capability": f"{device.compute_capability[0]}.{device.compute_capability[1]}",
        "multiprocessors": attr("MultiProcessorCount"),
        "max_threads_per_block": attr("MaxThreadsPerBlock"),
        "max_shared_memory_per_block": attr("MaxSharedMemoryPerBlock"),
        "total_memory": device.mem_info[1],
        "free_memory": device.mem_info[0],
    }


def choose_batch_size(
    requested: int,
    threads: int,
) -> int:
    if requested <= 0:
        raise ValueError("batch size must be > 0")
    if threads <= 0:
        raise ValueError("threads must be > 0")
    if requested % threads == 0:
        return requested
    rounded = ((requested + threads - 1) // threads) * threads
    logging.info(
        f"Adjusting batch size {requested:,} -> {rounded:,} "
        f"to keep grid dimensions exact."
    )
    return rounded


def reset_found_flag(flag: cp.ndarray) -> None:
    flag.fill(0)


def read_found_flag(flag: cp.ndarray) -> int:
    return int(flag.get()[0])


def launch_kernel(
    kernel,
    blocks: int,
    threads: int,
    state: tuple[int, int, int, int],
    nonce_base: int,
    found_flag: cp.ndarray,
    out_a: cp.ndarray,
    out_b: cp.ndarray,
    out_state: cp.ndarray,
) -> None:
    h0, h1, h2, h3 = state
    lo = nonce_base & 0xFFFFFFFF
    hi = (nonce_base >> 32) & 0xFFFFFFFF
    nonce64 = (hi << 32) | lo

    kernel(
        (blocks,),
        (threads,),
        (
            cp.uint32(h0),
            cp.uint32(h1),
            cp.uint32(h2),
            cp.uint32(h3),
            cp.uint64(nonce64),
            found_flag,
            out_a,
            out_b,
            out_state,
        ),
    )


def extract_kernel_result(
    out_a: cp.ndarray,
    out_b: cp.ndarray,
    out_state: cp.ndarray,
) -> tuple[bytes, bytes, tuple[int, int, int, int]]:
    a_words = [int(x) & 0xFFFFFFFF for x in out_a.get()]
    b_words = [int(x) & 0xFFFFFFFF for x in out_b.get()]
    next_state = tuple(int(x) & 0xFFFFFFFF for x in out_state.get())

    pair_a = struct.pack("<16I", *a_words)
    pair_b = struct.pack("<16I", *b_words)

    return pair_a, pair_b, next_state


# ==============================================================================
# 7. SEARCH LOOP
# ==============================================================================

def search_one_stage(
    *,
    label: str,
    kernel,
    state: tuple[int, int, int, int],
    batch_size: int,
    threads: int,
    found_flag: cp.ndarray,
    out_a: cp.ndarray,
    out_b: cp.ndarray,
    out_state: cp.ndarray,
    nonce_cursor: int,
    total_nonces: int,
    step: int,
    checkpoint_path: Path,
    checkpoint_pairs: list[tuple[bytes, bytes]],
    checkpoint_state: tuple[int, int, int, int],
) -> tuple[
    bytes,
    bytes,
    tuple[int, int, int, int],
    int,
    int,
]:
    blocks = batch_size // threads
    candidates_per_launch = batch_size * DEFAULT_OUTER * DEFAULT_INNER

    stage_start = time.perf_counter()
    launches = 0

    while True:
        reset_found_flag(found_flag)

        launch_base = nonce_cursor
        launch_kernel(
            kernel=kernel,
            blocks=blocks,
            threads=threads,
            state=state,
            nonce_base=launch_base,
            found_flag=found_flag,
            out_a=out_a,
            out_b=out_b,
            out_state=out_state,
        )

        cp.cuda.Stream.null.synchronize()

        launches += 1
        nonce_cursor += candidates_per_launch
        total_nonces += candidates_per_launch

        elapsed = max(time.perf_counter() - stage_start, 1e-9)
        rate = (launches * candidates_per_launch) / elapsed / 1e6

        progress = format_status_bar(step, PAIR_COUNT)
        sys.stdout.write(
            f"\r{progress} | {label}: "
            f"{launches * candidates_per_launch:13,d} "
            f"| Total: {total_nonces:16,d} "
            f"| {rate:8.2f} M/s"
        )
        sys.stdout.flush()

        if read_found_flag(found_flag):
            pair_a, pair_b, gpu_state = extract_kernel_result(
                out_a,
                out_b,
                out_state,
            )

            sys.stdout.write("\r" + " " * 140 + "\r")
            sys.stdout.flush()

            # Independent verification is intentionally done before the result
            # becomes part of the checkpoint chain.
            return (
                pair_a,
                pair_b,
                gpu_state,
                nonce_cursor,
                total_nonces,
            )


# ==============================================================================
# 8. HASHQUINE ASSEMBLY
# ==============================================================================

def assemble_hashquine(
    output_file: Path,
    pairs: list[tuple[bytes, bytes]],
) -> str:
    if len(pairs) != PAIR_COUNT:
        raise RuntimeError(
            f"Expected {PAIR_COUNT} collision pairs, got {len(pairs)}"
        )

    payload_a = b"".join(a for a, _ in pairs)
    if len(payload_a) != PAYLOAD_BYTES:
        raise RuntimeError(
            f"Collision payload length mismatch: {len(payload_a)}"
        )

    remaining_padding = PIXEL_DATA_SIZE - len(payload_a)
    if remaining_padding < 0:
        raise RuntimeError(
            f"Payload overflows BMP pixel buffer by {-remaining_padding} bytes"
        )

    baseline = BMP_HEADER + payload_a + (b"\x10" * remaining_padding)
    if len(baseline) != FILE_SIZE:
        raise RuntimeError(
            f"Baseline BMP length mismatch: {len(baseline)} != {FILE_SIZE}"
        )

    target_md5 = hashlib.md5(baseline).hexdigest().upper()

    # MD5 digest bytes are represented by the conventional left-to-right
    # hexadecimal digest. This preserves the original bit-selection scheme.
    target_int = int(target_md5, 16)

    selected_payload = bytearray(PAYLOAD_BYTES)
    offset = 0

    for i, (pair_a, pair_b) in enumerate(pairs):
        bit = (target_int >> (127 - i)) & 1
        selected = pair_b if bit else pair_a
        selected_payload[offset:offset + PAIR_BYTES] = selected
        offset += PAIR_BYTES

    final_bytes = (
        BMP_HEADER
        + bytes(selected_payload)
        + (b"\x10" * remaining_padding)
    )

    if len(final_bytes) != FILE_SIZE:
        raise RuntimeError(
            f"Final BMP length mismatch: {len(final_bytes)} != {FILE_SIZE}"
        )

    output_file.write_bytes(final_bytes)
    verified_md5 = hashlib.md5(final_bytes).hexdigest().upper()

    logging.info(f"├─ Output File:   {output_file}")
    logging.info(f"├─ Target Hash:   {target_md5}")
    logging.info(f"└─ Verified Hash: {verified_md5}")

    if target_md5 != verified_md5:
        raise RuntimeError(
            "Hashquine invariant failed: "
            f"target={target_md5}, verified={verified_md5}"
        )

    return verified_md5


# ==============================================================================
# 9. STATUS / CLI
# ==============================================================================

def format_status_bar(
    step: int,
    total: int = PAIR_COUNT,
    length: int = 24,
) -> str:
    percent = max(0.0, min(1.0, step / total))
    filled = int(length * percent)
    bar = "█" * filled + "░" * (length - filled)
    return f"[{bar}] {step:3d}/{total} ({percent * 100:5.1f}%)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CuPy/CUDA MD5 collision-chain hashquine experiment."
    )
    parser.add_argument(
        "--output",
        default="quine.bmp",
        help="Output BMP path (default: quine.bmp)",
    )
    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT_FILE,
        help="Checkpoint JSON path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"CUDA threads launched per kernel (default: {DEFAULT_BATCH_SIZE:,})",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        choices=(64, 128, 256, 512, 1024),
        help="CUDA threads per block",
    )
    parser.add_argument(
        "--start-over",
        action="store_true",
        help="Ignore/delete the current checkpoint and restart",
    )
    parser.add_argument(
        "--no-checkpoint-verify",
        action="store_true",
        help=(
            "Skip re-verification of old pairs when loading a checkpoint. "
            "Not recommended, but useful for debugging."
        ),
    )
    return parser


def validate_cuda_environment(threads: int) -> dict:
    runtime_version = cp.cuda.runtime.runtimeGetVersion()
    driver_version = cp.cuda.runtime.driverGetVersion()
    info = get_gpu_info()

    max_threads = info.get("max_threads_per_block")
    if max_threads is not None and threads > max_threads:
        raise RuntimeError(
            f"Requested {threads} threads/block but GPU allows {max_threads}"
        )

    logging.info("CUDA environment:")
    logging.info(f"  GPU: {info['name']}")
    logging.info(f"  Compute capability: {info['compute_capability']}")
    logging.info(f"  SMs: {info['multiprocessors']}")
    logging.info(f"  CUDA runtime: {runtime_version}")
    logging.info(f"  CUDA driver: {driver_version}")
    logging.info(
        "  Free / total GPU memory: %.1f / %.1f GiB",
        info["free_memory"] / 2**30,
        info["total_memory"] / 2**30,
    )

    return info


# ==============================================================================
# 10. MAIN
# ==============================================================================

def main() -> int:
    args = build_parser().parse_args()

    configure_logging()

    logging.info("=" * 78)
    logging.info("Hashquine CUDA experiment starting")
    logging.info(
        f"Python {platform.python_version()} | "
        f"CuPy {cp.__version__}"
    )
    logging.info("=" * 78)

    try:
        verify_md5_reference()
        logging.info("✅ CPU MD5 reference self-test passed.")

        validate_cuda_environment(args.threads)

        checkpoint_path = Path(args.checkpoint)
        output_path = Path(args.output)

        if args.start_over and checkpoint_path.exists():
            checkpoint_path.unlink()
            logging.info(f"🧹 Removed checkpoint: {checkpoint_path}")

        # The user's original algorithm operates with 256-thread kernel code.
        # Keep this default, but allow experimentation with other launch widths.
        batch_size = choose_batch_size(args.batch_size, args.threads)

        if batch_size < args.threads:
            raise RuntimeError(
                "batch size must be >= threads per block"
            )

        # This implementation uses fixed kernel loop counts. Keep accounting
        # explicit so the progress numbers remain honest.
        attempts_per_thread = DEFAULT_OUTER * DEFAULT_INNER
        candidates_per_launch = batch_size * attempts_per_thread

        logging.info(
            f"Kernel configuration: {batch_size:,} threads/launch, "
            f"{args.threads} threads/block, "
            f"{batch_size // args.threads:,} blocks"
        )
        logging.info(
            f"Search accounting: {attempts_per_thread:,} candidate attempts/thread "
            f"= {candidates_per_launch:,} candidate attempts/launch"
        )

        checkpoint = load_checkpoint(checkpoint_path)

        if checkpoint.step == PAIR_COUNT:
            logging.info("🎯 Checkpoint already contains 128 verified collision pairs.")
            verified = assemble_hashquine(output_path, checkpoint.pairs)
            logging.info(f"✅ Existing checkpoint produced verified hashquine: {verified}")
            return 0

        module = cp.RawModule(
            code=cuda_code,
            options=(
                "--std=c++14",
            ),
        )
        kernel_b1 = module.get_function("gpu_md5_collision_block1_opt")
        kernel_b2 = module.get_function("gpu_md5_collision_block2_opt")

        # Device-side buffers are persistent across all launches.
        found_flag_gpu = cp.zeros(1, dtype=cp.uint32)
        out_a_gpu = cp.zeros(16, dtype=cp.uint32)
        out_b_gpu = cp.zeros(16, dtype=cp.uint32)
        out_next_h_gpu = cp.zeros(4, dtype=cp.uint32)

        # Warm-up compilation and a tiny synchronization.
        found_flag_gpu.fill(0)
        cp.cuda.Stream.null.synchronize()
        logging.info("✅ CUDA kernels loaded.")

        state = checkpoint.state
        pairs = list(checkpoint.pairs)
        total_nonces = checkpoint.total_nonces
        nonce_cursor = checkpoint.nonce_cursor

        run_start = time.perf_counter()

        logging.info(
            f"Resuming at pair {checkpoint.step}/{PAIR_COUNT}; "
            f"nonce cursor={nonce_cursor:,}"
        )

        for step in range(checkpoint.step, PAIR_COUNT):
            step_start = time.perf_counter()

            # ------------------------------------------------------------------
            # Stage 1
            # ------------------------------------------------------------------
            b1_a, b1_b, b1_gpu_state, nonce_cursor, total_nonces = search_one_stage(
                label="B1",
                kernel=kernel_b1,
                state=state,
                batch_size=batch_size,
                threads=args.threads,
                found_flag=found_flag_gpu,
                out_a=out_a_gpu,
                out_b=out_b_gpu,
                out_state=out_next_h_gpu,
                nonce_cursor=nonce_cursor,
                total_nonces=total_nonces,
                step=step,
                checkpoint_path=checkpoint_path,
                checkpoint_pairs=pairs,
                checkpoint_state=state,
            )

            # CPU reference checks the exact state transition from the beginning
            # of this stage. This prevents a bad GPU hit from poisoning B2.
            b1_state = md5_compress_block(b1_a, state)
            b1_state_b = md5_compress_block(b1_b, state)

            expected_delta = (
                0x80000000,
                0x82000000,
                0x82000000,
                0x82000000,
            )
            actual_delta = tuple(
                (b1_state_b[i] - b1_state[i]) & 0xFFFFFFFF
                for i in range(4)
            )

            if actual_delta != expected_delta:
                raise RuntimeError(
                    f"GPU B1 candidate failed CPU differential check: "
                    f"expected={expected_delta!r} actual={actual_delta!r}"
                )

            if tuple(b1_gpu_state) != tuple(b1_state):
                raise RuntimeError(
                    "GPU B1 next-state disagrees with CPU reference: "
                    f"gpu={tuple(b1_gpu_state)!r}, cpu={b1_state!r}"
                )

            logging.info(
                f"↪ Step {step + 1:3d}: B1 candidate independently verified."
            )

            # ------------------------------------------------------------------
            # Stage 2
            # ------------------------------------------------------------------
            b2_a, b2_b, b2_gpu_state, nonce_cursor, total_nonces = search_one_stage(
                label="B2",
                kernel=kernel_b2,
                state=b1_state,
                batch_size=batch_size,
                threads=args.threads,
                found_flag=found_flag_gpu,
                out_a=out_a_gpu,
                out_b=out_b_gpu,
                out_state=out_next_h_gpu,
                nonce_cursor=nonce_cursor,
                total_nonces=total_nonces,
                step=step,
                checkpoint_path=checkpoint_path,
                checkpoint_pairs=pairs,
                checkpoint_state=state,
            )

            pair_a = b1_a + b2_a
            pair_b = b1_b + b2_b

            next_state = verify_collision_pair(
                state,
                pair_a,
                pair_b,
            )

            if tuple(b2_gpu_state) != next_state:
                raise RuntimeError(
                    "GPU B2 next-state disagrees with CPU reference: "
                    f"gpu={tuple(b2_gpu_state)!r}, cpu={next_state!r}"
                )

            pairs.append((pair_a, pair_b))
            state = next_state

            checkpoint = Checkpoint(
                step=step + 1,
                state=state,
                pairs=pairs,
                total_nonces=total_nonces,
                nonce_cursor=nonce_cursor,
            )
            save_checkpoint(checkpoint_path, checkpoint)

            elapsed = time.perf_counter() - step_start
            logging.info(
                f"🎉 Pair {step + 1:3d}/{PAIR_COUNT} complete "
                f"in {elapsed:.2f}s | "
                f"total nonces={total_nonces:,}"
            )

        elapsed_total = time.perf_counter() - run_start

        logging.info("=" * 78)
        logging.info(
            f"✅ Generated {len(pairs)} verified collision pairs "
            f"in {elapsed_total:.2f}s."
        )
        logging.info(f"Total candidate accounting: {total_nonces:,}")

        digest = assemble_hashquine(output_path, pairs)

        logging.info(f"🎉 Hashquine complete: {output_path}")
        logging.info(f"Final MD5: {digest}")

        # Only remove the checkpoint after successful final assembly.
        checkpoint_path.unlink(missing_ok=True)

        return 0

    except KeyboardInterrupt:
        logging.warning("Interrupted by user.")
        return 130
    except cp.cuda.runtime.CUDARuntimeError as exc:
        logging.exception("CUDA runtime error.")
        return 2
    except Exception:
        logging.exception("Fatal error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
