#!/usr/bin/env python3
"""Minimal 7z extractor using only the Python standard library (no 7z tool or py7zr needed).

Supports what audio archives normally use: Copy, LZMA, LZMA2, Delta and BCJ-x86 (via lzma FORMAT_RAW filter chains),
BZip2 and Deflate, plain or encoded (compressed) headers, solid or non-solid blocks. No encryption, no BCJ2.
Every extracted file is checked against the CRC32 stored in the archive; a mismatch aborts.
Folders (solid blocks) are decoded in parallel worker processes.

Used by prepare_manifests.py (``unpack``) for the Clotho audio archives; also runnable on its own:

    python data/replay/un7z.py ARCHIVE.7z OUT_DIR [--workers 8]
"""

from __future__ import annotations

import argparse
import bz2
import io
import lzma
import os
import struct
import sys
import time
import zlib
from multiprocessing import Pool

SIG = b"7z\xbc\xaf\x27\x1c"
K_END, K_HEADER, K_ARCHIVE_PROPS, K_ADD_STREAMS, K_MAIN_STREAMS, K_FILES = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05
K_PACK, K_UNPACK, K_SUBSTREAMS, K_SIZE, K_CRC, K_FOLDER, K_CODERS_UNPACK_SIZE = 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C
K_NUM_UNPACK_STREAM, K_EMPTY_STREAM, K_EMPTY_FILE, K_NAME, K_WIN_ATTR, K_ENCODED_HEADER, K_DUMMY = (
    0x0D, 0x0E, 0x0F, 0x11, 0x15, 0x17, 0x19)

COPY, DELTA, X86, LZMA1, LZMA2, BZIP2, DEFLATE = (b"\x00", b"\x03", b"\x03\x03\x01\x03", b"\x03\x01\x01", b"\x21",
                                                  b"\x04\x02\x02", b"\x04\x01\x08")


class R:
    def __init__(self, b: bytes):
        self.b, self.p = b, 0

    def byte(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def bytes(self, n: int) -> bytes:
        v = self.b[self.p:self.p + n]
        if len(v) != n:
            raise ValueError("header truncated")
        self.p += n
        return v

    def u32(self) -> int:
        return struct.unpack("<I", self.bytes(4))[0]

    def num(self) -> int:
        first, mask, value = self.byte(), 0x80, 0
        for i in range(8):
            if not first & mask:
                return value | ((first & (mask - 1)) << (8 * i))
            value |= self.byte() << (8 * i)
            mask >>= 1
        return value


def bits(r: R, n: int) -> list:
    out, mask, cur = [], 0, 0
    for _ in range(n):
        if mask == 0:
            cur, mask = r.byte(), 0x80
        out.append(bool(cur & mask))
        mask >>= 1
    return out


def digests(r: R, n: int) -> list:
    defined = [True] * n if r.byte() else bits(r, n)
    return [r.u32() if d else None for d in defined]


def skip_data(r: R) -> None:
    r.bytes(r.num())


def read_pack_info(r: R) -> dict:
    pos, n = r.num(), r.num()
    sizes, pid = [], r.num()
    while pid != K_END:
        if pid == K_SIZE:
            sizes = [r.num() for _ in range(n)]
        elif pid == K_CRC:
            digests(r, n)
        else:
            skip_data(r)
        pid = r.num()
    return {"pos": pos, "sizes": sizes}


def read_folder(r: R) -> dict:
    coders = []
    for _ in range(r.num()):
        flag = r.byte()
        if flag & 0x80:
            raise ValueError("alternative coder methods not supported")
        cid = r.bytes(flag & 0x0F)
        nin, nout = (r.num(), r.num()) if flag & 0x10 else (1, 1)
        props = r.bytes(r.num()) if flag & 0x20 else b""
        coders.append({"id": cid, "nin": nin, "nout": nout, "props": props})
    tin, tout = sum(c["nin"] for c in coders), sum(c["nout"] for c in coders)
    binds = [(r.num(), r.num()) for _ in range(tout - 1)]  # (in_index, out_index)
    npacked = tin - len(binds)
    if npacked == 1:
        packed = [next(i for i in range(tin) if i not in {b[0] for b in binds})]
    else:
        packed = [r.num() for _ in range(npacked)]
    return {"coders": coders, "binds": binds, "packed": packed, "tout": tout}


def read_unpack_info(r: R) -> list:
    if r.num() != K_FOLDER:
        raise ValueError("expected kFolder")
    nf = r.num()
    if r.byte() != 0:
        raise ValueError("external folders not supported")
    folders = [read_folder(r) for _ in range(nf)]
    if r.num() != K_CODERS_UNPACK_SIZE:
        raise ValueError("expected kCodersUnPackSize")
    for f in folders:
        f["sizes"] = [r.num() for _ in range(f["tout"])]
        bound_out = {b[1] for b in f["binds"]}
        f["main_out"] = next(i for i in range(f["tout"]) if i not in bound_out)
        f["unpack_size"] = f["sizes"][f["main_out"]]
        f["crc"] = None
    pid = r.num()
    while pid != K_END:
        if pid == K_CRC:
            for f, c in zip(folders, digests(r, nf)):
                f["crc"] = c
        else:
            skip_data(r)
        pid = r.num()
    return folders


def read_substreams(r: R, folders: list) -> tuple:
    nums = [1] * len(folders)
    pid = r.num()
    while pid not in (K_CRC, K_SIZE, K_END):
        if pid == K_NUM_UNPACK_STREAM:
            nums = [r.num() for _ in folders]
        else:
            skip_data(r)
        pid = r.num()
    sizes = []
    for f, n in zip(folders, nums):
        if n == 0:
            continue
        s = 0
        for _ in range(n - 1):
            if pid != K_SIZE:
                raise ValueError("multiple substreams without kSize")
            v = r.num()
            sizes.append(v)
            s += v
        sizes.append(f["unpack_size"] - s)
    if pid == K_SIZE:
        pid = r.num()
    n_unknown = sum(n for f, n in zip(folders, nums) if not (n == 1 and f["crc"] is not None))
    dig = None
    while pid != K_END:
        if pid == K_CRC:
            dig = digests(r, n_unknown)
        else:
            skip_data(r)
        pid = r.num()
    crcs, k = [], 0
    for f, n in zip(folders, nums):
        if n == 1 and f["crc"] is not None:
            crcs.append(f["crc"])
        else:
            for _ in range(n):
                crcs.append(dig[k] if dig else None)
                k += 1
    return nums, sizes, crcs


def read_streams_info(r: R) -> dict:
    out = {"pack": None, "folders": [], "nums": None, "sizes": None, "crcs": None}
    pid = r.num()
    if pid == K_PACK:
        out["pack"] = read_pack_info(r)
        pid = r.num()
    if pid == K_UNPACK:
        out["folders"] = read_unpack_info(r)
        pid = r.num()
    if pid == K_SUBSTREAMS:
        out["nums"], out["sizes"], out["crcs"] = read_substreams(r, out["folders"])
        pid = r.num()
    else:
        out["nums"] = [1] * len(out["folders"])
        out["sizes"] = [f["unpack_size"] for f in out["folders"]]
        out["crcs"] = [f["crc"] for f in out["folders"]]
    if pid != K_END:
        raise ValueError(f"streams info: unexpected id {pid}")
    return out


def read_files_info(r: R) -> list:
    n = r.num()
    empty_stream, empty_file, names, attrs = [False] * n, None, None, [None] * n
    while True:
        pid = r.num()
        if pid == K_END:
            break
        data = R(r.bytes(r.num()))
        if pid == K_EMPTY_STREAM:
            empty_stream = bits(data, n)
        elif pid == K_EMPTY_FILE:
            empty_file = bits(data, sum(empty_stream))
        elif pid == K_NAME:
            if data.byte() != 0:
                raise ValueError("external names not supported")
            names = data.b[1:].decode("utf-16-le").split("\x00")[:n]
        elif pid == K_WIN_ATTR:
            defined = [True] * n if data.byte() else bits(data, n)
            if data.byte() != 0:
                raise ValueError("external attributes not supported")
            attrs = [data.u32() if d else None for d in defined]
    files, ei = [], 0
    for i in range(n):
        is_dir = False
        if empty_stream[i]:
            is_file = bool(empty_file[ei]) if empty_file else False
            ei += 1
            is_dir = not is_file
        if attrs[i] is not None and attrs[i] & 0x10:
            is_dir = True
        files.append({"name": names[i], "has_stream": not empty_stream[i], "is_dir": is_dir})
    return files


def chain_for(folder: dict) -> list:
    """Order coders from the folder's unbound output down to the packed input (liblzma filter order)."""
    coders = folder["coders"]
    out_base, in_base, o, i = [], [], 0, 0
    for c in coders:
        out_base.append(o)
        in_base.append(i)
        o += c["nout"]
        i += c["nin"]
    if any(c["nin"] != 1 or c["nout"] != 1 for c in coders):
        raise ValueError("complex coders (e.g. BCJ2) not supported")
    order, out_idx = [], folder["main_out"]
    bind_by_in = {b[0]: b[1] for b in folder["binds"]}
    while True:
        ci = out_base.index(out_idx)
        order.append(coders[ci])
        nxt = bind_by_in.get(in_base[ci])
        if nxt is None:
            break
        out_idx = nxt
    return order


def make_decoder(folder: dict):
    order = chain_for(folder)
    ids = [c["id"] for c in order]
    if ids == [COPY]:
        return None
    if ids == [BZIP2]:
        return bz2.BZ2Decompressor()
    if ids == [DEFLATE]:
        return zlib.decompressobj(-15)
    filters = []
    for c in order:
        if c["id"] == DELTA:
            filters.append({"id": lzma.FILTER_DELTA, "dist": c["props"][0] + 1})
        elif c["id"] == X86:
            filters.append({"id": lzma.FILTER_X86})
        elif c["id"] == LZMA1:
            p0 = c["props"][0]
            dsz = struct.unpack("<I", c["props"][1:5])[0]
            filters.append({"id": lzma.FILTER_LZMA1, "lc": p0 % 9, "lp": (p0 // 9) % 5, "pb": p0 // 45,
                            "dict_size": max(4096, min(dsz, 1 << 30))})
        elif c["id"] == LZMA2:
            p = c["props"][0]
            dsz = 0xFFFFFFFF if p >= 40 else (2 | (p & 1)) << (p // 2 + 11)
            filters.append({"id": lzma.FILTER_LZMA2, "dict_size": max(4096, min(dsz, 1 << 30))})
        else:
            raise ValueError(f"unsupported coder {c['id'].hex()}")
    return lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)


def decode_folder(path: str, offset: int, pack_size: int, folder: dict, sink) -> None:
    """Stream-decode one folder, calling sink(bytes) on the output (exactly folder unpack_size bytes)."""
    need = folder["unpack_size"]
    dec = make_decoder(folder)
    with open(path, "rb") as f:
        f.seek(offset)
        left = pack_size
        if dec is None:
            while need > 0:
                chunk = f.read(min(1 << 22, need))
                sink(chunk)
                need -= len(chunk)
            return
        is_lzma = isinstance(dec, lzma.LZMADecompressor)
        while need > 0:
            if not is_lzma or dec.needs_input:
                if left <= 0:
                    if is_lzma:
                        raise ValueError("packed stream exhausted")
                    chunk = b""
                else:
                    chunk = f.read(min(1 << 22, left))
                    left -= len(chunk)
            else:
                chunk = b""
            if is_lzma:
                out = dec.decompress(chunk, max_length=min(1 << 24, need))
            else:
                out = dec.decompress(chunk)
            if out:
                out = out[:need]
                sink(out)
                need -= len(out)
            elif not chunk and (not is_lzma or dec.eof):
                break
    if need:
        raise ValueError(f"short folder output, {need} bytes missing")


def parse(path: str) -> dict:
    with open(path, "rb") as f:
        sh = f.read(32)
        if sh[:6] != SIG:
            raise ValueError("not a 7z archive")
        if zlib.crc32(sh[12:32]) != struct.unpack("<I", sh[8:12])[0]:
            raise ValueError("start header CRC mismatch")
        noff, nsize, ncrc = struct.unpack("<QQI", sh[12:32])
        f.seek(32 + noff)
        hb = f.read(nsize)
    if zlib.crc32(hb) != ncrc:
        raise ValueError("next header CRC mismatch")
    while hb[0] == K_ENCODED_HEADER:
        r = R(hb)
        r.byte()
        si = read_streams_info(r)
        buf = io.BytesIO()
        off = 32 + si["pack"]["pos"]
        for fo, ps in zip(si["folders"], si["pack"]["sizes"]):
            decode_folder(path, off, ps, fo, buf.write)
            off += ps
        hb = buf.getvalue()
        if si["folders"][0]["crc"] is not None and zlib.crc32(hb) != si["folders"][0]["crc"]:
            raise ValueError("encoded header CRC mismatch")
    r = R(hb)
    if r.num() != K_HEADER:
        raise ValueError("expected kHeader")
    pid = r.num()
    main, files = None, []
    if pid == K_ARCHIVE_PROPS:
        while r.num() != K_END:
            skip_data(r)
        pid = r.num()
    if pid == K_ADD_STREAMS:
        read_streams_info(r)
        pid = r.num()
    if pid == K_MAIN_STREAMS:
        main = read_streams_info(r)
        pid = r.num()
    if pid == K_FILES:
        files = read_files_info(r)
        pid = r.num()
    if pid != K_END:
        raise ValueError(f"header: unexpected id {pid}")
    # pack-stream offsets per folder, and file -> (folder, size, crc)
    offs, off, pi = [], 32 + main["pack"]["pos"], 0
    for fo in main["folders"]:
        npk = len(fo["packed"])
        if npk != 1:
            raise ValueError("multi-packed-stream folders not supported")
        offs.append((off, main["pack"]["sizes"][pi]))
        off += main["pack"]["sizes"][pi]
        pi += 1
    streams = iter(zip(main["sizes"], main["crcs"]))
    per_folder = [[] for _ in main["folders"]]
    fi = 0
    remaining = list(main["nums"])
    for fl in files:
        if not fl["has_stream"]:
            continue
        while remaining[fi] == 0:
            fi += 1
        size, crc = next(streams)
        per_folder[fi].append({"name": fl["name"], "size": size, "crc": crc})
        remaining[fi] -= 1
    return {"folders": main["folders"], "offs": offs, "per_folder": per_folder, "files": files}


def safe_join(out: str, name: str) -> str:
    name = name.replace("\\", "/")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or name.startswith("/"):
        raise ValueError(f"unsafe member name {name!r}")
    return os.path.join(out, *parts)


def extract_folder(args: tuple) -> tuple:
    path, out, k, off, psize, folder, members = args
    state = {"i": 0, "fh": None, "left": 0, "crc": 0, "done": 0, "bytes": 0}

    def open_next():
        while state["i"] < len(members):
            m = members[state["i"]]
            dst = safe_join(out, m["name"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            state.update(fh=open(dst + ".part", "wb"), left=m["size"], crc=0, dst=dst)
            if m["size"] > 0:
                return
            close_cur()

    def close_cur():
        m = members[state["i"]]
        state["fh"].close()
        if m["crc"] is not None and state["crc"] != m["crc"]:
            raise ValueError(f"CRC mismatch for {m['name']}")
        os.replace(state["dst"] + ".part", state["dst"])
        state["i"] += 1
        state["done"] += 1
        state["fh"] = None

    def sink(b: bytes):
        mv = memoryview(b)
        while len(mv):
            if state["fh"] is None:
                open_next()
                if state["fh"] is None:
                    raise ValueError("more data than members")
            n = min(len(mv), state["left"])
            state["fh"].write(mv[:n])
            state["crc"] = zlib.crc32(mv[:n], state["crc"])
            state["left"] -= n
            state["bytes"] += n
            mv = mv[n:]
            if state["left"] == 0:
                close_cur()

    open_next()
    decode_folder(path, off, psize, folder, sink)
    if state["fh"] is not None or state["i"] != len(members):
        raise ValueError(f"folder {k}: {len(members) - state['i']} members not completed")
    return k, state["done"], state["bytes"]


def extract_archive(archive: str, out: str, workers: int = 8) -> None:
    t0 = time.time()
    info = parse(archive)
    nfiles = sum(len(m) for m in info["per_folder"])
    coders = {"+".join(c["id"].hex() for c in chain_for(fo)) for fo in info["folders"]}
    print(f"[7z] {archive}: {len(info['folders'])} folders, {nfiles} file streams, "
          f"{sum(1 for f in info['files'] if f['is_dir'])} dirs, coders {sorted(coders)}, "
          f"unpacked {sum(fo['unpack_size'] for fo in info['folders']) / 1e9:.2f} GB", flush=True)
    os.makedirs(out, exist_ok=True)
    for f in info["files"]:
        if f["is_dir"]:
            os.makedirs(safe_join(out, f["name"]), exist_ok=True)
        elif not f["has_stream"]:
            open(safe_join(out, f["name"]), "wb").close()
    jobs = [(archive, out, k, off, ps, fo, mem)
            for k, (fo, (off, ps), mem) in enumerate(zip(info["folders"], info["offs"], info["per_folder"]))]
    done = tot = 0
    with Pool(max(1, min(workers, len(jobs)))) as pool:
        for k, n, b in pool.imap_unordered(extract_folder, jobs):
            done += n
            tot += b
            print(f"[7z] folder {k} ok: {n} files, {b / 1e6:.0f} MB; total {done}/{nfiles} files "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"[7z] done {archive}: files={done} bytes={tot} crc_ok=all ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive")
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    extract_archive(a.archive, a.out, a.workers)


if __name__ == "__main__":
    sys.exit(main())
