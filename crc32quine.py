import time
import zlib
import torch


# --- 1. Vectorized IEEE 802.3 CRC32 JIT Kernel ---
@torch.jit.script
def crc32_gpu_batch(byte_tensor: torch.Tensor) -> torch.Tensor:
    """Computes IEEE 802.3 CRC32 across full file byte arrays in parallel on GPU."""
    poly = torch.tensor(0xEDB88320, dtype=torch.int64, device=byte_tensor.device)
    crc = torch.full(
        (byte_tensor.shape[0],),
        0xFFFFFFFF,
        dtype=torch.int64,
        device=byte_tensor.device,
    )

    for i in range(byte_tensor.shape[1]):
        byte_val = byte_tensor[:, i].to(torch.int64)
        crc = crc ^ byte_val
        for _ in range(8):
            mask = -(crc & 1)
            crc = (crc >> 1) ^ (poly & mask)

    return (~crc) & 0xFFFFFFFF


# --- 2. 5x7 Font Glyphs ---
def get_font_tensor():
    font_data = {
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
    glyphs = []
    for char in "0123456789ABCDEF":
        matrix = [[int(c) for c in row] for row in font_data[char]]
        glyphs.append(matrix)
    return torch.tensor(glyphs, dtype=torch.uint8), font_data


# --- 3. BMP Header Generator ---
def create_bmp_header(width: int, height: int) -> bytes:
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
    return bytes(header)


# --- 4. Main GPU Quine Search ---
def find_true_visual_quine_gpu(filename="quine.bmp", batch_size=2_000_000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"🚀 Running Vectorized GPU Visual Quine Search on: {device.type.upper()}"
    )
    if device.type == "cuda":
        print(f"ℹ️ Device: {torch.cuda.get_device_name(0)}")

    WIDTH, HEIGHT = 100, 16
    BG_COLOR = torch.tensor([16, 16, 16], dtype=torch.uint8, device=device)
    FG_COLOR = torch.tensor([0, 255, 128], dtype=torch.uint8, device=device)

    bmp_header = create_bmp_header(WIDTH, HEIGHT)
    header_tensor = torch.tensor(
        list(bmp_header), dtype=torch.uint8, device=device
    )

    master_img = BG_COLOR.repeat(HEIGHT, WIDTH, 1)

    hex_glyphs, font_data = get_font_tensor()
    hex_glyphs = hex_glyphs.to(device)
    prefix_str = "CRC: 0x"

    for i, char in enumerate(prefix_str):
        matrix = torch.tensor(
            [[int(c) for c in row] for row in font_data[char]], device=device
        )
        start_x = 8 + i * 6
        start_y = 4
        for r in range(7):
            for c in range(5):
                if matrix[r, c] == 1:
                    bmp_y = HEIGHT - 1 - (start_y + r)
                    master_img[bmp_y, start_x + c] = FG_COLOR

    master_pixels = master_img.reshape(-1)
    full_file_template = torch.cat([header_tensor, master_pixels])

    # Pre-allocate batch buffer on GPU VRAM
    batch_files = full_file_template.repeat(batch_size, 1)

    # --- Pre-compute exact GPU Byte Index Scatter Map ---
    offsets = []
    for d in range(8):
        char_x = 8 + (7 + d) * 6
        for r in range(7):
            bmp_y = HEIGHT - 1 - (4 + r)
            for c in range(5):
                base = 54 + (bmp_y * WIDTH + (char_x + c)) * 3
                offsets.append([base, base + 1, base + 2])

    # Index tensor shape: [1, 840] -> expand to [batch_size, 840]
    pixel_indices = (
        torch.tensor(offsets, device=device, dtype=torch.int64)
        .reshape(1, -1)
        .expand(batch_size, -1)
    )

    start_nonce = 0
    start_time = time.time()

    print(
        f"ℹ️ Batch size: {batch_size:,} | File size: {len(full_file_template)} bytes"
    )
    print("------------------------------------------------------------------")

    while True:
        nonces = torch.arange(
            start_nonce,
            start_nonce + batch_size,
            dtype=torch.int64,
            device=device,
        )

        shifts = torch.tensor(
            [28, 24, 20, 16, 12, 8, 4, 0], device=device
        ).unsqueeze(1)
        digits = (nonces.unsqueeze(0) >> shifts) & 0xF

        # Shape: [batch_size, 8, 7, 5] -> flatten to [batch_size, 280, 1]
        rendered_digits = hex_glyphs[digits.transpose(0, 1)].reshape(
            batch_size, 280, 1
        )

        # Broadcast color values [batch_size, 280, 3] -> flatten to [batch_size, 840]
        flat_colors = torch.where(
            rendered_digits == 1, FG_COLOR, BG_COLOR
        ).reshape(batch_size, 840)

        # ONE single CUDA scatter operation per batch step
        batch_files.scatter_(dim=1, index=pixel_indices, src=flat_colors)

        # Vectorized CUDA CRC32 algorithm across batch
        crc_results = crc32_gpu_batch(batch_files)

        # Check for GPU matches
        matches = (crc_results == nonces).nonzero(as_tuple=True)[0]

        if len(matches) > 0:
            match_idx = matches[0].item()
            winning_nonce = start_nonce + match_idx
            winning_bytes = batch_files[match_idx].cpu().numpy().tobytes()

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
            print(
                f"└─ True GPU Speed:       {(winning_nonce + 1) / elapsed / 1e6:.2f}M nonces/sec"
            )
            return

        start_nonce += batch_size
        elapsed = time.time() - start_time
        rate = start_nonce / elapsed
        print(
            f"Tested {start_nonce:,} nonces... ({rate/1e6:.2f}M nonces/sec)",
            end="\r",
        )


if __name__ == "__main__":
    find_true_visual_quine_gpu("quine.bmp", batch_size=2_000_000)