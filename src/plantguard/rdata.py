"""Streaming reader for one R data frame saved with save() (gzip + XDR, the format used by the Tennessee Eastman files).

Why: the largest file is 0.8 GB on disk but about 4.2 GB as a table in memory. This reader never holds more than one
column at a time, writing each straight into a column-major (Fortran-order) .npy file on disk, so it runs on a
4 GB machine. Only the parts of R's serialization format these files use are handled; anything else raises.

Format reference: R Internals, "Serialization Formats".
"""
import gzip
import struct

import numpy as np

NILVALUE, SYMSXP, LISTSXP, CHARSXP, INTSXP, REALSXP, STRSXP, VECSXP, REFSXP = 254, 1, 2, 9, 13, 14, 16, 19, 255
HAS_ATTR, HAS_TAG = 1 << 9, 1 << 10
CHUNK = 1 << 22                      # values read per step for long columns


class Reader:
    def __init__(self, stream):
        self.s = stream
        self.refs = []                   # symbols already seen (R writes repeats as references)

    def raw(self, n):
        b = self.s.read(n)
        if len(b) != n:
            raise EOFError("file ended early")
        return b

    def int(self):
        return struct.unpack(">i", self.raw(4))[0]

    def length(self):
        n = self.int()
        if n == -1:                      # long vector: two more ints
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def header(self):
        magic = self.raw(5)
        if magic not in (b"RDX2\n", b"RDX3\n"):
            raise ValueError(f"not an R save file: {magic!r}")
        if self.raw(2) != b"X\n":
            raise ValueError("only the XDR (binary) format is supported")
        version = self.int()
        self.int(), self.int()           # R version that wrote it, oldest R that can read it
        if version == 3:
            self.raw(self.int())         # native encoding name

    def charsxp(self):
        flags = self.int()
        if flags & 0xFF != CHARSXP:
            raise ValueError(f"expected a string, got type {flags & 0xFF}")
        n = self.int()
        return None if n == -1 else self.raw(n).decode("utf-8")

    def symbol(self):
        flags = self.int()
        kind = flags & 0xFF
        if kind == REFSXP:
            return self.refs[(flags >> 8) - 1]
        if kind != SYMSXP:
            raise ValueError(f"expected a name, got type {kind}")
        name = self.charsxp()
        self.refs.append(name)
        return name

    def value(self, flags=None):
        """Small objects only (attributes): returns Python values."""
        flags = self.int() if flags is None else flags
        kind = flags & 0xFF
        if kind == NILVALUE:
            return None
        if kind == STRSXP:
            return [self.charsxp() for _ in range(self.length())], self.attributes(flags)
        if kind == INTSXP:
            return np.frombuffer(self.raw(4 * self.length()), ">i4").astype(np.int64), self.attributes(flags)
        if kind == REALSXP:
            return np.frombuffer(self.raw(8 * self.length()), ">f8").astype(np.float64), self.attributes(flags)
        if kind == LISTSXP:
            return self.pairlist(flags)
        raise ValueError(f"unsupported R type {kind} in attributes")

    def attributes(self, flags):
        return self.pairlist(self.int()) if flags & HAS_ATTR else {}

    def pairlist(self, flags):
        out = {}
        while flags & 0xFF == LISTSXP:
            if flags & HAS_ATTR:
                self.value()
            tag = self.symbol() if flags & HAS_TAG else None
            out[tag] = self.value()
            flags = self.int()
        if flags & 0xFF != NILVALUE:
            raise ValueError("badly ended list")
        return out


def read_frame_to_npy(path, out_dir, dtype=np.float32):
    """Writes every column of the single data frame in `path` to out_dir as one (rows, columns) Fortran-order
    .npy file `X.npy`, plus `columns.txt`. Returns (object name, column names, rows)."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "rb") as stream:
        r = Reader(stream)
        r.header()
        flags = r.int()
        if flags & 0xFF != LISTSXP or not flags & HAS_TAG:
            raise ValueError("expected one named object")
        name = r.symbol()
        frame_flags = r.int()
        if frame_flags & 0xFF != VECSXP:
            raise ValueError("expected a data frame (a list of columns)")
        n_cols = r.length()
        X = None
        for j in range(n_cols):
            cflags = r.int()
            kind = cflags & 0xFF
            if kind not in (REALSXP, INTSXP):
                raise ValueError(f"column {j}: unsupported type {kind}")
            n = r.length()
            if X is None:
                X = np.lib.format.open_memmap(out_dir / "X.npy", mode="w+", dtype=dtype, shape=(n, n_cols), fortran_order=True)
            elif n != X.shape[0]:
                raise ValueError("columns have different lengths")
            width, code = (8, ">f8") if kind == REALSXP else (4, ">i4")
            done = 0
            while done < n:
                k = min(CHUNK, n - done)
                X[done:done + k, j] = np.frombuffer(r.raw(width * k), code)
                done += k
            if cflags & HAS_ATTR:
                r.attributes(cflags)
        attrs = r.attributes(frame_flags)
        names = attrs.get("names", ([], {}))[0]
        if len(names) != n_cols:
            raise ValueError("column names missing")
        X.flush()
        rows = X.shape[0]
        del X
    (out_dir / "columns.txt").write_text("\n".join(names) + "\n")
    return name, names, rows
