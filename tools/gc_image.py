"""Read GameCube disc images (plain ISO/GCM or Dolphin RVZ) and list/extract files.

Only what the importers need: random access to the disc bytes and the GCM file
system. RVZ "junk" regions (padding that Dolphin regenerates from a PRNG) are
returned as zeros; they only occur outside file data. Images are read-only.

    python tools/gc_image.py "roms/Super Mario Sunshine (Europe)....rvz" --list
    python tools/gc_image.py IMAGE --extract data/scene/airport0.szs --out airport0.szs
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

try:
    import zstandard
except ImportError:  # pragma: no cover - dependency is checked when RVZ is opened
    zstandard = None

RVZ_MAGIC = b"RVZ\x01"
WIA_MAGIC = b"WIA\x01"
COMPRESSED_FLAG = 0x80000000


class ImageError(ValueError):
    pass


def _decompress(method, payload, limit):
    if method == 0:  # none
        return bytes(payload)
    if method == 5:  # zstd
        if zstandard is None:
            raise ImageError("RVZ images need the 'zstandard' package (pip install zstandard)")
        return zstandard.ZstdDecompressor().decompressobj().decompress(bytes(payload))[:limit]
    raise ImageError(f"unsupported RVZ compression method {method}")


def _unpack_rvz_group(data, packed_size):
    """Expand an RVZ-packed group: (size|junk flag, [seed]) records; junk becomes zeros.

    `packed_size` is the length of the packed stream (the group's data after zstd), not of its output.
    """
    out = bytearray()
    cursor = 0
    data = data[:packed_size]
    while cursor + 4 <= len(data):
        (size,) = struct.unpack_from(">I", data, cursor)
        cursor += 4
        junk = bool(size & COMPRESSED_FLAG)
        size &= ~COMPRESSED_FLAG
        if junk:
            cursor += 68  # 17 big-endian words of PRNG seed
            out.extend(bytes(size))
        else:
            out.extend(data[cursor:cursor + size])
            cursor += size
    return bytes(out)


class Image:
    """Random-access view of a disc's bytes."""

    def __init__(self, path):
        self.path = Path(path)
        self.file = self.path.open("rb")
        try:
            head = self.file.read(4)
            self.file.seek(0)
            self.rvz = head == RVZ_MAGIC
            if head == WIA_MAGIC:
                raise ImageError("WIA images are not supported; use RVZ or a plain ISO")
            self._cache = {}
            if self.rvz:
                self._open_rvz()
            else:
                self.file.seek(0, 2)
                self.size = self.file.tell()
        except BaseException:
            self.file.close()
            raise

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _open_rvz(self):
        f = self.file
        raw = f.read(0x48 + 220)
        (disc_size,) = struct.unpack_from(">I", raw, 12)
        if disc_size != 220:
            raise ImageError("unexpected RVZ disc header size")
        # file head: magic4 ver4 compat4 disc_size4 disc_hash20 iso_size8 wia_size8 hash20
        self.size = struct.unpack_from(">Q", raw, 4 + 4 + 4 + 4 + 20)[0]
        d = 0x48
        (disc_type, self.method, _level, self.chunk) = struct.unpack_from(">IIiI", raw, d)
        self.dhead = raw[d + 16:d + 16 + 128]
        o = d + 16 + 128
        (partition_count, _psize, _poff) = struct.unpack_from(">IIQ", raw, o)
        o += 4 + 4 + 8 + 20
        (raw_count, raw_off, raw_size, group_count, group_off, group_size) = struct.unpack_from(">IQIIQI", raw, o)
        if partition_count:
            raise ImageError("RVZ images with partitions (Wii) are not supported by this GameCube reader")
        f.seek(raw_off)
        entries = _decompress(self.method, f.read(raw_size), raw_count * 24)
        self.raw_entries = [struct.unpack_from(">QQII", entries, i * 24) for i in range(raw_count)]
        f.seek(group_off)
        groups = _decompress(self.method, f.read(group_size), group_count * 12)
        self.groups = [struct.unpack_from(">III", groups, i * 12) for i in range(group_count)]

    def _group_bytes(self, index, length):
        if index in self._cache:
            return self._cache[index]
        offset, size, packed = self.groups[index]
        stored = size & ~COMPRESSED_FLAG
        if stored == 0:
            data = bytes(length)
        else:
            self.file.seek(offset * 4)
            payload = self.file.read(stored)
            data = _decompress(self.method, payload, 1 << 30) if size & COMPRESSED_FLAG else payload
            if packed:
                data = _unpack_rvz_group(data, packed)
            data = data[:length].ljust(length, b"\0")
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[index] = data
        return data

    def read(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ImageError("read outside the disc image")
        if not self.rvz:
            self.file.seek(offset)
            return self.file.read(length)
        out = bytearray()
        position, end = offset, offset + length
        while position < end:
            if position < 0x80:
                take = min(end, 0x80) - position
                out.extend(self.dhead[position:position + take])
                position += take
                continue
            for raw_offset, raw_size, first_group, group_total in self.raw_entries:
                skip = raw_offset % 0x8000
                start = raw_offset - skip
                span = raw_size + skip
                if start <= position < start + span:
                    break
            else:
                raise ImageError(f"disc offset {position:#x} is not covered by the RVZ index")
            relative = position - start
            group = first_group + relative // self.chunk
            inside = relative % self.chunk
            length_here = min(self.chunk, span - (relative // self.chunk) * self.chunk)
            block = self._group_bytes(group, length_here)
            take = min(end - position, length_here - inside)
            out.extend(block[inside:inside + take])
            position += take
        return bytes(out)


class FileSystem:
    """The GCM file table (boot.bin -> FST)."""

    def __init__(self, image):
        self.image = image
        header = image.read(0, 0x440)
        self.game_id = header[:6].decode("ascii", "replace")
        self.title = header[0x20:0x60].split(b"\0")[0].decode("shift_jis", "replace")
        fst_offset, fst_size = struct.unpack_from(">II", header, 0x424)
        table = image.read(fst_offset, fst_size)
        (count,) = struct.unpack_from(">I", table, 8)
        names = 12 * count
        self.entries = {}
        directories = [("", count)]
        parents = {0: ""}
        for index in range(1, count):
            flag_name, a, b = struct.unpack_from(">III", table, index * 12)
            is_dir = flag_name >> 24
            name_offset = flag_name & 0xFFFFFF
            end = table.index(b"\0", names + name_offset)
            name = table[names + name_offset:end].decode("shift_jis", "replace")
            while directories and index >= directories[-1][1]:
                directories.pop()
            parent = directories[-1][0] if directories else ""
            path = f"{parent}/{name}" if parent else name
            if is_dir:
                directories.append((path, b))
            else:
                self.entries[path] = (a, b)

    def list(self, prefix=""):
        return sorted(p for p in self.entries if p.startswith(prefix))

    def read(self, path):
        try:
            offset, size = self.entries[path]
        except KeyError:
            raise ImageError(f"no such file in the image: {path}") from None
        return self.image.read(offset, size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--list", nargs="?", const="", metavar="PREFIX")
    parser.add_argument("--extract", metavar="PATH")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    with Image(args.image) as image:
        fs = FileSystem(image)
        print(f"{fs.game_id} {fs.title} ({image.size} bytes, {'RVZ' if image.rvz else 'ISO'})")
        if args.list is not None:
            for path in fs.list(args.list):
                print(f"{fs.entries[path][1]:>10} {path}")
        if args.extract:
            data = fs.read(args.extract)
            (args.out or Path(Path(args.extract).name)).write_bytes(data)
            print(f"wrote {len(data)} bytes")


if __name__ == "__main__":
    main()
