import hashlib
import time
import cupy as cp
import numpy as np

# --- 1. 5x7 Font Representation ---
FONT_DATA = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["01110", "10001", "00001", "00110", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "M": ["10001", "11011", "10101", "10001", "10001", "10001", "10001"],
    ":": ["00000", "00100", "00000", "00000", "00100", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
}


# --- 2. Create Static BMP Template (112x16 pixels) ---
def create_static_bmp_template(width=112, height=16):
    row_bytes = (width * 3 + 3) & ~3  # 336 bytes per row
    img_size = row_bytes * height
    file_size = 54 + img_size

    header = bytearray(54)
    header[0:2] = b"BM"
    header[2:6] = file_size.to_bytes(4, "little")
    header[10:14] = (54).to_bytes(4, "little")
    header[14:18] = (40).to_bytes(4, "little")
    header[18:22] = width.to_bytes(4, "little")
    header[22:26] = height.to_bytes(4, "little")
    header[26:28] = (1).to_bytes(2, "little")
    header[28:30] = (24).to_bytes(2, "little")
    header[34:38] = img_size.to_bytes(4, "little")

    img = np.full((height, width, 3), 16, dtype=np.uint8)
    fg_color = np.array([0, 255, 128], dtype=np.uint8)

    prefix_str = "MD5: 0x"
    for i, char in enumerate(prefix_str):
        matrix = [[int(c) for c in row] for row in FONT_DATA[char]]
        start_x = 8 + i * 6
        start_y = 4
        for r in range(7):
            for c in range(5):
                if matrix[r][c] == 1:
                    bmp_y = height - 1 - (start_y + r)
                    img[bmp_y, start_x + c] = fg_color

    full_template = bytearray(header) + bytearray(img.tobytes())
    return np.frombuffer(full_template, dtype=np.uint8)


# --- 3. Native BMP CuPy 40-Bit MD5 Deep Search CUDA Code ---
cuda_code = r"""
#define F(x, y, z) (((x) & (y)) | ((~(x)) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~(z))))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~(z))))
#define ROTLEFT(a, b) (((a) << (b)) | ((a) >> (32 - (b))))

#define FF(a, b, c, d, x, s, ac) { (a) += F((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define GG(a, b, c, d, x, s, ac) { (a) += G((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define HH(a, b, c, d, x, s, ac) { (a) += H((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }
#define II(a, b, c, d, x, s, ac) { (a) += I((b), (c), (d)) + (x) + (ac); (a) = ROTLEFT((a), (s)); (a) += (b); }

__device__ __forceinline__ unsigned char get_file_byte(
    int j,
    unsigned long long nonce,
    const unsigned char* static_template,
    const unsigned char font_5x7[16][7],
    const unsigned char* fg,
    const unsigned char* bg
) {
    if (j < 54) return static_template[j];
    if (j < 5430) {
        int p = j - 54;
        int pixel = p / 3;
        int channel = p % 3;
        int bmp_y = pixel / 112;
        int x = pixel % 112;
        int r = 11 - bmp_y;

        if (r >= 0 && r < 7 && x >= 50 && x < 110) {
            int c = (x - 50) % 6;
            if (c < 5) {
                int d = (x - 50) / 6;  // Digit index 0..9
                unsigned int digit_val = (unsigned int)((nonce >> ((9 - d) * 4)) & 0xFULL);
                int bit = (font_5x7[digit_val][r] >> (4 - c)) & 1;
                return bit ? fg[channel] : bg[channel];
            }
        }
        return static_template[j];
    }
    // MD5 Padding for 5,430-byte file (43,440 bits = 0x000A9A80)
    if (j == 5430) return 0x80;
    if (j == 5432) return 0x80;
    if (j == 5433) return 0x9A;
    if (j == 5434) return 0x0A;
    return 0x00;
}

extern "C" __global__
void md5_bmp_gpu_search(
    unsigned long long start_nonce,
    const unsigned char* __restrict__ static_template,
    unsigned int* __restrict__ found_flag,
    unsigned long long* __restrict__ winning_nonce,
    unsigned int total_threads
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    unsigned long long nonce = start_nonce + tid;

    const unsigned char font_5x7[16][7] = {
        {14, 17, 19, 21, 25, 17, 14}, { 4, 12,  4,  4,  4,  4, 14},
        {14, 17,  1,  2,  4,  8, 31}, {14, 17,  1,  6,  1, 17, 14},
        { 2,  6, 10, 18, 31,  2,  2}, {31, 16, 30,  1,  1, 17, 14},
        { 6,  8, 16, 30, 17, 17, 14}, {31,  1,  2,  4,  8,  8,  8},
        {14, 17, 17, 14, 17, 17, 14}, {14, 17, 17, 15,  1,  2, 12},
        {14, 17, 16, 16, 16, 17, 14}, {28, 18, 17, 17, 17, 18, 28},
        {31, 16, 16, 30, 16, 16, 31}, {31, 16, 16, 30, 16, 16, 16}
    };

    const unsigned char fg[3] = {0, 255, 128};  // BGR
    const unsigned char bg[3] = {16, 16, 16};   // BGR

    unsigned int h0 = 0x67452301;
    unsigned int h1 = 0xefcdab89;
    unsigned int h2 = 0x98badcfe;
    unsigned int h3 = 0x10325476;

    unsigned int m[16];

    // Process 85 64-byte blocks for 5,440-byte padded file
    for (int blk = 0; blk < 85; blk++) {
        int base_byte = blk * 64;

        for (int w = 0; w < 16; w++) {
            int idx = base_byte + w * 4;
            unsigned int b0 = get_file_byte(idx,     nonce, static_template, font_5x7, fg, bg);
            unsigned int b1 = get_file_byte(idx + 1, nonce, static_template, font_5x7, fg, bg);
            unsigned int b2 = get_file_byte(idx + 2, nonce, static_template, font_5x7, fg, bg);
            unsigned int b3 = get_file_byte(idx + 3, nonce, static_template, font_5x7, fg, bg);

            m[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }

        unsigned int a = h0, b = h1, c = h2, d = h3;

        // Round 1
        FF(a, b, c, d, m[ 0],  7, 0xd76aa478); FF(d, a, b, c, m[ 1], 12, 0xe8c7b756);
        FF(c, d, a, b, m[ 2], 17, 0x242070db); FF(b, c, d, a, m[ 3], 22, 0xc1bdceee);
        FF(a, b, c, d, m[ 4],  7, 0xf57c0faf); FF(d, a, b, c, m[ 5], 12, 0x4787c62a);
        FF(c, d, a, b, m[ 6], 17, 0xa8304613); FF(b, c, d, a, m[ 7], 22, 0xfd469501);
        FF(a, b, c, d, m[ 8],  7, 0x698098d8); FF(d, a, b, c, m[ 9], 12, 0x8b44f7af);
        FF(c, d, a, b, m[10], 17, 0xffff5bb1); FF(b, c, d, a, m[11], 22, 0x895cd7be);
        FF(a, b, c, d, m[12],  7, 0x6b901122); FF(d, a, b, c, m[13], 12, 0xfd987193);
        FF(c, d, a, b, m[14], 17, 0xa679438e); FF(b, c, d, a, m[15], 22, 0x49b40821);

        // Round 2
        GG(a, b, c, d, m[ 1],  5, 0xf61e2562); GG(d, a, b, c, m[ 6],  9, 0xc040b340);
        GG(c, d, a, b, m[11], 14, 0x265e5a51); GG(b, c, d, a, m[ 0], 20, 0xe9b6c7aa);
        GG(a, b, c, d, m[ 5],  5, 0xd62f105d); GG(d, a, b, c, m[10],  9, 0x02441453);
        GG(c, d, a, b, m[15], 14, 0xd8a1e681); GG(b, c, d, a, m[ 4], 20, 0xe7d3fbc8);
        GG(a, b, c, d, m[ 9],  5, 0x21e1cde6); GG(d, a, b, c, m[14],  9, 0xc33707d6);
        GG(c, d, a, b, m[ 3], 14, 0xf4d50d87); GG(b, c, d, a, m[ 8], 20, 0x455a14ed);
        GG(a, b, c, d, m[13],  5, 0xa9e3e905); GG(d, a, b, c, m[ 2],  9, 0xfcefa3f8);
        GG(c, d, a, b, m[ 7], 14, 0x676f02d9); GG(b, c, d, a, m[12], 20, 0x8d2a4c8a);

        // Round 3
        HH(a, b, c, d, m[ 5],  4, 0xfffa3942); HH(d, a, b, c, m[ 8], 11, 0x8771f681);
        HH(c, d, a, b, m[11], 16, 0x6d9d6122); HH(b, c, d, a, m[14], 23, 0xfde5380c);
        HH(a, b, c, d, m[ 1],  4, 0xa4beea44); HH(d, a, b, c, m[ 4], 11, 0x4bdecfa9);
        HH(c, d, a, b, m[ 7], 16, 0xf6bb4b60); HH(b, c, d, a, m[10], 23, 0xbebfbc70);
        HH(a, b, c, d, m[13],  4, 0x289b7ec6); HH(d, a, b, c, m[ 0], 11, 0xeaa127fa);
        HH(c, d, a, b, m[ 3], 16, 0xd4ef3085); HH(b, c, d, a, m[ 6], 23, 0x04881d05);
        HH(a, b, c, d, m[ 9],  4, 0xd9d4d039); HH(d, a, b, c, m[12], 11, 0xe6db99e5);
        HH(c, d, a, b, m[15], 16, 0x1fa27cf8); HH(b, c, d, a, m[ 2], 23, 0xc4ac5665);

        // Round 4
        II(a, b, c, d, m[ 0],  6, 0xf4292244); II(d, a, b, c, m[ 7], 10, 0x432aff97);
        II(c, d, a, b, m[14], 15, 0xab9423a7); II(b, c, d, a, m[ 5], 21, 0xfc93a039);
        II(a, b, c, d, m[12],  6, 0x655b59c3); II(d, a, b, c, m[ 3], 10, 0x8f0ccc92);
        II(c, d, a, b, m[10], 15, 0xffeff47d); II(b, c, d, a, m[ 1], 21, 0x85845dd1);
        II(a, b, c, d, m[ 8],  6, 0x6fa87e4f); II(d, a, b, c, m[15], 10, 0xfe2ce6e0);
        II(c, d, a, b, m[ 6], 15, 0xa3014314); II(b, c, d, a, m[13], 21, 0x4e0811a1);
        II(a, b, c, d, m[ 4],  6, 0xf7537e82); II(d, a, b, c, m[11], 10, 0xbd3af235);
        II(c, d, a, b, m[ 2], 15, 0x2ad7d2bb); II(b, c, d, a, m[ 9], 21, 0xeb86d391);

        h0 += a; h1 += b; h2 += c; h3 += d;
    }

    // Expected MD5 digest bytes for top 10 hex digits
    unsigned int expected_a = (unsigned int)(((nonce >> 32) & 0xFF) |
                                            (((nonce >> 24) & 0xFF) << 8) |
                                            (((nonce >> 16) & 0xFF) << 16) |
                                            (((nonce >> 8) & 0xFF) << 24));
    unsigned int expected_b_byte0 = (unsigned int)(nonce & 0xFF);

    if (h0 == expected_a && (h1 & 0xFF) == expected_b_byte0) {
        if (atomicCAS(found_flag, 0, 1) == 0) {
            *winning_nonce = nonce;
        }
    }
}
"""


# --- 4. Main Execution ---
def run_40bit_md5_bmp_search(filename="quine_md5_40bit.bmp", batch_size=4_000_000):
    print("🚀 Initializing 40-Bit (10 Hex Digit) Native BMP MD5 Engine on RTX 5080...")

    module = cp.RawModule(code=cuda_code)
    kernel = module.get_function("md5_bmp_gpu_search")

    static_template_gpu = cp.array(create_static_bmp_template(), dtype=cp.uint8)
    found_flag_gpu = cp.zeros(1, dtype=cp.uint32)
    winning_nonce_gpu = cp.zeros(1, dtype=cp.uint64)

    threads_per_block = 256
    blocks_per_grid = (batch_size + threads_per_block - 1) // threads_per_block

    start_nonce = 0
    start_time = time.time()
    TOTAL_40BIT_SPACE = 2**40  # 1.099 Trillion Nonces

    print(f"ℹ️ Target: 10 Hex Characters (`MD5: 0xXXXXXXXXXX`)")
    print(f"ℹ️ Total Search Space: {TOTAL_40BIT_SPACE:,} nonces")
    print("------------------------------------------------------------------")

    while True:
        kernel(
            (blocks_per_grid,),
            (threads_per_block,),
            (
                cp.uint64(start_nonce),
                static_template_gpu,
                found_flag_gpu,
                winning_nonce_gpu,
                cp.uint32(batch_size),
            ),
        )

        cp.cuda.Stream.null.synchronize()

        if int(found_flag_gpu.get()[0]) == 1:
            winning_nonce = int(winning_nonce_gpu.get()[0])
            hex_str = f"{winning_nonce:010X}"

            # Reconstruct winning `.bmp` image on CPU
            template_cpu = bytearray(static_template_gpu.get().tobytes())
            fg_color = [0, 255, 128]
            bg_color = [16, 16, 16]

            for d in range(10):
                digit_val = (winning_nonce >> ((9 - d) * 4)) & 0xF
                char_x = 50 + d * 6
                matrix = [[int(c) for c in row] for row in FONT_DATA[f"{digit_val:X}"]]

                for r in range(7):
                    bmp_y = 15 - (4 + r)
                    for c in range(5):
                        pixel_idx = 54 + (bmp_y * 112 + (char_x + c)) * 3
                        color = fg_color if matrix[r][c] == 1 else bg_color
                        template_cpu[pixel_idx : pixel_idx + 3] = color

            winning_bytes = bytes(template_cpu)

            with open(filename, "wb") as f:
                f.write(winning_bytes)

            full_md5_digest = hashlib.md5(winning_bytes).hexdigest().upper()
            elapsed = time.time() - start_time

            print(f"\n\n🎉 10-CHARACTER NATIVE BMP MD5 QUINE FOUND ON GPU!")
            print(f"├─ Saved File:          {filename}")
            print(f"├─ Rendered Text:       MD5: 0x{hex_str}")
            print(f"├─ Full File MD5 Hash:  {full_md5_digest}")
            print(f"├─ Total Nonces Tested: {winning_nonce + 1:,}")
            print(f"├─ Time Taken:          {elapsed:.2f}s")
            print(f"└─ True GPU Speed:       {(winning_nonce + 1) / elapsed / 1e6:.2f}M nonces/sec")
            return

        start_nonce += batch_size
        elapsed = time.time() - start_time
        rate = start_nonce / elapsed
        progress_pct = (start_nonce / TOTAL_40BIT_SPACE) * 100
        eta_hours = (TOTAL_40BIT_SPACE - start_nonce) / rate / 3600 if rate > 0 else 0

        print(
            f"🔍 [{progress_pct:5.2f}%] Tested {start_nonce:,} nonces | "
            f"Rate: {rate/1e6:6.2f}M/sec | Elapsed: {elapsed:4.0f}s | "
            f"ETA: {eta_hours:.2f}h",
            end="\r",
        )


if __name__ == "__main__":
    run_40bit_md5_bmp_search("quine_md5_40bit.bmp", batch_size=4_000_000)