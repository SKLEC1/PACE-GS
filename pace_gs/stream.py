"""Edit only a v4 SPZ SH stream. Other compressed attribute payloads remain verbatim."""

import ctypes as C, struct
from pathlib import Path
import numpy as np


class Stream:
    def __init__(self, path, dll=None):
        b = Path(path).read_bytes()
        if b[:4] != b"NGSP" or struct.unpack_from("<I", b, 4)[0] != 4:
            raise ValueError("SPZ v4 only")
        self.n = struct.unpack_from("<I", b, 8)[0]
        self.toc = struct.unpack_from("<I", b, 16)[0]
        if b[12] != 3 or b[15] != 6 or not self.n or self.toc < 32:
            raise ValueError("degree 3 only")
        off = self.toc + 96
        self.head = bytearray(b[:off])
        self.lens = []
        self.frame = []
        for i in range(6):
            c, u = struct.unpack_from("<QQ", b, self.toc + 16 * i)
            self.frame.append(b[off : off + c])
            self.lens.append(u)
            off += c
        if off != len(b) or self.lens[5] != 45 * self.n:
            raise ValueError("unexpected stock input")
        self.z = None
        if dll is not None:
            self._bind(dll)
        else:
            import zstandard as zstd

            self.encoder = zstd.ZstdCompressor(level=12)
            self.decoder = zstd.ZstdDecompressor()
        self.base = self.unpack(self.frame[5], self.lens[5]).reshape(self.n, 15, 3)

    def _bind(self, dll):
        self.z = C.CDLL(str(dll))
        z = self.z
        u = C.c_size_t
        p = C.c_void_p
        z.ZSTD_compressBound.argtypes = [u]
        z.ZSTD_compressBound.restype = u
        z.ZSTD_compress.argtypes = [p, u, p, u, C.c_int]
        z.ZSTD_compress.restype = u
        z.ZSTD_decompress.argtypes = [p, u, p, u]
        z.ZSTD_decompress.restype = u
        z.ZSTD_isError.argtypes = [u]
        z.ZSTD_isError.restype = C.c_uint

    def unpack(self, data, size):
        if self.z is None:
            buf = self.decoder.decompress(data, max_output_size=size)
            if len(buf) != size:
                raise ValueError("invalid frame length")
            return np.frombuffer(buf, dtype="u1")
        z = self.z
        t = C.create_string_buffer(size)
        m = z.ZSTD_decompress(t, size, data, len(data))
        if z.ZSTD_isError(m) or m != size:
            raise ValueError("invalid compressed stream")
        return np.frombuffer(t.raw, dtype="u1")

    def code(self, array, stream=5):
        a = np.ascontiguousarray(array, dtype="u1")
        if (
            (stream == 5 and a.shape != self.base.shape)
            or (stream == 2 and a.shape != (self.n, 3))
            or stream not in (2, 5)
        ):
            raise ValueError("wrong attribute layout")
        return self.compress(a)

    def compress(self, a):
        a = np.ascontiguousarray(a, dtype="u1")
        if self.z is None:
            return self.encoder.compress(a)
        z = self.z
        t = C.create_string_buffer(z.ZSTD_compressBound(a.nbytes))
        m = z.ZSTD_compress(t, len(t), a.ctypes.data, a.nbytes, 12)
        if z.ZSTD_isError(m):
            raise RuntimeError("Zstd encode")
        return t.raw[:m]

    def fixed_bytes(self):
        return len(self.head) + sum(map(len, self.frame[:5]))

    def save(self, path, shframe, index=5):
        if index not in (2, 5):
            raise ValueError("unsupported stream")
        self.save_many(path, {index: shframe})

    def save_many(self, path, replacements):
        if not replacements or set(replacements) - {2, 5}:
            raise ValueError("unsupported stream")
        hd = bytearray(self.head)
        for index, frame in replacements.items():
            struct.pack_into("<QQ", hd, self.toc + index * 16, len(frame), self.lens[index])
        with Path(path).open("xb") as f:
            f.write(hd)
            for i, b in enumerate(self.frame):
                f.write(replacements.get(i, b))

    @staticmethod
    def quant(x, bits):
        # Byte-for-byte stock quantizeSH, including round-half-away and signed / truncation.
        step = 1 << (8 - bits)
        a = np.asarray(x, dtype="f4") * 128.0
        q = (np.sign(a) * np.floor(abs(a) + 0.5)).astype("i4") + 128
        return (np.trunc((q + step // 2) / step).astype("i4") * step).clip(0, 255).astype("u1")
