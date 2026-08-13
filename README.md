# crc32quine

![CRC32 Quine](quine.bmp)

Use the cupy version:

```bash
uv run crc32quine_cupy.py
```


## Verification
![Verification](verification.png)

To check run:
```bash
python3 -c "import zlib; print(f'0x{zlib.crc32(open(\"quine.bmp\", \"rb\").read()):08X}')"
```


---

## Notes

Check `nvidia-smi` to see which version of CUDA is installed so that `cupy` can be installed with the correct version. For example, if CUDA 13 is installed, run:

```bash
pip install cupy-cuda13x
```
