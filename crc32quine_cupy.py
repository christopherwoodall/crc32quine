import time
import zlib
import numpy as np
import cupy as cp


# --- 1. Generate 256-Entry IEEE 802.3 CRC32 Lookup Table ---
def get_crc32_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            if c & 1:
                c = 0xEDB88320 ^ (c >> 1)
            else:
                c >>= 1
        table.append(c)
    return np.array(table, dtype=np.uint32)


# --- 2. 5x7 Font Representation ---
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
    "R": ["11110", "10001", "10001", "11110", "10010", "10001", "10001"],
    ":": ["00000", "00100", "00000", "00000", "00100", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
}


# --- 3. Create Static BMP File Template ---
def create_static_bmp_template(width=100, height=16):
    row_bytes = (width * 3 + 3) & ~3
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

    prefix_str = "CRC: 0x"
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


# --- 4. Raw CUDA C++ Kernel String ---
cuda_code = r"""
extern "C" __global__
void quine_search_kernel(
    unsigned int start_nonce,
    const unsigned char* __restrict__ static_template,
    const unsigned int* __restrict__ crc_table,
    unsigned int* __restrict__ found_flag,
    unsigned int* __restrict__ winning_nonce,
    unsigned int total_threads
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    unsigned int nonce = start_nonce + tid;

    const unsigned char font_5x7[16][7] = {
        {14, 17, 19, 21, 25, 17, 14}, { 4, 12,  4,  4,  4,  4, 14},
        {14, 17,  1,  2,  4,  8, 31}, {14, 17,  1,  6,  1, 17, 14},
        { 2,  6, 10, 18, 31,  2,  2}, {31, 16, 30,  1,  1, 17, 14},
        { 6,  8, 16, 30, 17, 17, 14}, {31,  1,  2,  4,  8,  8,  8},
        {14, 17, 17, 14, 17, 17, 14}, {14, 17, 17, 15,  1,  2, 12},
        {14, 17, 17, 31, 17, 17, 17}, {30, 17, 17, 30, 17, 17, 30},
        {14, 17, 16, 16, 16, 17, 14}, {28, 18, 17, 17, 17, 18, 28},
        {31, 16, 16, 30, 16, 16, 31}, {31, 16, 16, 30, 16, 16, 16}
    };

    const unsigned char fg[3] = {0, 255, 128};  // BGR
    const unsigned char bg[3] = {16, 16, 16};   // BGR

    unsigned int crc = 0xFFFFFFFF;

    for (int j = 0; j < 4854; j++) {
        unsigned char b;
        if (j >= 54) {
            int p = j - 54;
            int pixel = p / 3;
            int channel = p % 3;
            int bmp_y = pixel / 100;
            int x = pixel % 100;
            int r = 11 - bmp_y;

            if (r >= 0 && r < 7 && x >= 50 && x < 97) {
                int c = (x - 50) % 6;
                if (c < 5) {
                    int d = (x - 50) / 6;
                    unsigned int digit_val = (nonce >> (28 - d * 4)) & 0xF;
                    int bit = (font_5x7[digit_val][r] >> (4 - c)) & 1;
                    b = bit ? fg[channel] : bg[channel];
                } else {
                    b = static_template[j];
                }
            } else {
                b = static_template[j];
            }
        } else {
            b = static_template[j];
        }

        crc = (crc >> 8) ^ crc_table[(crc ^ b) & 0xFF];
    }

    crc = ~crc;

    if (crc == nonce) {
        if (atomicCAS(found_flag, 0, 1) == 0) {
            *winning_nonce = nonce;
        }
    }
}
"""


# --- 5. Main Execution ---
def run_cupy_quine_search(filename="quine.bmp", batch_size=8_000_000):
    print("🚀 Initializing CuPy NVRTC Raw CUDA C++ Engine...")

    module = cp.RawModule(code=cuda_code)
    kernel = module.get_function("quine_search_kernel")

    crc_table_gpu = cp.array(get_crc32_table(), dtype=cp.uint32)
    static_template_gpu = cp.array(create_static_bmp_template(), dtype=cp.uint8)

    found_flag_gpu = cp.zeros(1, dtype=cp.uint32)
    winning_nonce_gpu = cp.zeros(1, dtype=cp.uint32)

    threads_per_block = 256
    blocks_per_grid = (batch_size + threads_per_block - 1) // threads_per_block

    start_nonce = 0
    start_time = time.time()

    print(f"ℹ️ Batch size: {batch_size:,} nonces per grid launch")
    print("------------------------------------------------------------------")

    while True:
        kernel(
            (blocks_per_grid,),
            (threads_per_block,),
            (
                cp.uint32(start_nonce),
                static_template_gpu,
                crc_table_gpu,
                found_flag_gpu,
                winning_nonce_gpu,
                cp.uint32(batch_size),
            ),
        )

        cp.cuda.Stream.null.synchronize()

        if int(found_flag_gpu.get()[0]) == 1:
            winning_nonce = int(winning_nonce_gpu.get()[0])

            template_cpu = bytearray(static_template_gpu.get().tobytes())
            fg_color = [0, 255, 128]
            bg_color = [16, 16, 16]

            for d in range(8):
                digit_val = (winning_nonce >> (28 - d * 4)) & 0xF
                char_x = 50 + d * 6
                matrix = [[int(c) for c in row] for row in FONT_DATA[f"{digit_val:X}"]]

                for r in range(7):
                    bmp_y = 15 - (4 + r)
                    for c in range(5):
                        pixel_idx = 54 + (bmp_y * 100 + (char_x + c)) * 3
                        color = fg_color if matrix[r][c] == 1 else bg_color
                        template_cpu[pixel_idx : pixel_idx + 3] = color

            winning_bytes = bytes(template_cpu)

            with open(filename, "wb") as f:
                f.write(winning_bytes)

            verified_crc = zlib.crc32(winning_bytes)
            elapsed = time.time() - start_time

            print(f"\n\n🎉 TRUE VISUAL QUINE FOUND ON GPU!")
            print(f"├─ File Saved:          {filename}")
            print(f"├─ Rendered Nonce:      0x{winning_nonce:08X}")
            print(f"├─ zlib Verified CRC32: 0x{verified_crc:08X}")
            print(f"├─ Total Nonces Tested: {winning_nonce + 1:,}")
            print(f"├─ Time Taken:          {elapsed:.2f}s")
            print(f"└─ True GPU Speed:       {(winning_nonce + 1) / elapsed / 1e6:.2f}M nonces/sec")
            return

        start_nonce += batch_size
        elapsed = time.time() - start_time
        rate = start_nonce / elapsed
        print(f"Tested {start_nonce:,} nonces... ({rate/1e6:.2f}M nonces/sec)", end="\r")


if __name__ == "__main__":
    run_cupy_quine_search("quine.bmp", batch_size=8_000_000)