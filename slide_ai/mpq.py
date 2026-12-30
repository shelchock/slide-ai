"""Lecture minimale d'archives MPQ (cartes Warcraft III .w3m / .w3x), chiffrement compris.

Only what it takes to read the files of a map: encrypted hash and block tables,
encrypted files (key derived from the name), sectors compressed with zlib or bzip2.
"""
from __future__ import annotations

import bz2
import struct
import zlib

_EXISTS = 0x80000000
_SINGLE_UNIT = 0x01000000
_SECTOR_CRC = 0x04000000
_ENCRYPTED = 0x00010000
_FIX_KEY = 0x00020000
_COMPRESS = 0x00000200
_IMPLODE = 0x00000100

_HASH_OFFSET, _HASH_A, _HASH_B, _HASH_KEY = 0, 1, 2, 3


def _make_crypt_table():
    seed = 0x00100001
    table = [0] * 0x500
    for i in range(256):
        index = i
        for _ in range(5):
            seed = (seed * 125 + 3) % 0x2AAAAB
            hi = (seed & 0xFFFF) << 16
            seed = (seed * 125 + 3) % 0x2AAAAB
            lo = seed & 0xFFFF
            table[index] = hi | lo
            index += 0x100
    return table


_CRYPT = _make_crypt_table()


def hash_string(name: str, hash_type: int) -> int:
    seed1, seed2 = 0x7FED7FED, 0xEEEEEEEE
    for ch in name.upper().encode("latin1"):
        value = _CRYPT[(hash_type << 8) + ch]
        seed1 = (value ^ (seed1 + seed2)) & 0xFFFFFFFF
        seed2 = (ch + seed1 + seed2 + (seed2 << 5) + 3) & 0xFFFFFFFF
    return seed1


def decrypt(data: bytes, key: int) -> bytes:
    """Decrypts by 32-bit words; the bytes left over at the end are not encrypted."""
    n = len(data) // 4
    values = struct.unpack("<%dI" % n, data[: 4 * n])
    out = [0] * n
    seed2 = 0xEEEEEEEE
    for i, v in enumerate(values):
        seed2 = (seed2 + _CRYPT[0x400 + (key & 0xFF)]) & 0xFFFFFFFF
        v = (v ^ (key + seed2)) & 0xFFFFFFFF
        key = (((~key << 0x15) + 0x11111111) | (key >> 0x0B)) & 0xFFFFFFFF
        seed2 = (v + seed2 + (seed2 << 5) + 3) & 0xFFFFFFFF
        out[i] = v
    return struct.pack("<%dI" % n, *out) + data[4 * n:]


def encrypt(data: bytes, key: int) -> bytes:
    n = len(data) // 4
    values = struct.unpack("<%dI" % n, data[: 4 * n])
    out = [0] * n
    seed2 = 0xEEEEEEEE
    for i, v in enumerate(values):
        seed2 = (seed2 + _CRYPT[0x400 + (key & 0xFF)]) & 0xFFFFFFFF
        out[i] = (v ^ (key + seed2)) & 0xFFFFFFFF
        key = (((~key << 0x15) + 0x11111111) | (key >> 0x0B)) & 0xFFFFFFFF
        seed2 = (v + seed2 + (seed2 << 5) + 3) & 0xFFFFFFFF
    return struct.pack("<%dI" % n, *out) + data[4 * n:]


def write_archive(path: str, files: dict, sector_shift: int = 3):
    """Writes an MPQ archive (format 0): files compressed with zlib per sector, not encrypted.

    `files`: {name with backslashes: content}. A (listfile) is added.
    """
    files = dict(files)
    files.pop("(attributes)", None)
    files["(listfile)"] = ("\r\n".join(n for n in files if n != "(listfile)") + "\r\n").encode("latin1")
    sector_size = 512 << sector_shift
    header_size = 32
    body = bytearray()
    blocks = []
    for name, data in files.items():
        offset = header_size + len(body)
        n_sectors = (len(data) + sector_size - 1) // sector_size
        sectors = []
        for i in range(n_sectors):
            raw = data[i * sector_size:(i + 1) * sector_size]
            packed = b"\x02" + zlib.compress(raw, 9)
            sectors.append(packed if len(packed) < len(raw) else raw)
        table = [4 * (n_sectors + 1)]
        for s in sectors:
            table.append(table[-1] + len(s))
        chunk = struct.pack("<%dI" % len(table), *table) + b"".join(sectors)
        body += chunk
        blocks.append((offset, len(chunk), len(data), _EXISTS | _COMPRESS))
    hash_size = 16
    while hash_size < 2 * len(files):
        hash_size *= 2
    table = [(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF, 0xFF, 0xFFFFFFFF)] * hash_size
    for block_index, name in enumerate(files):
        i = hash_string(name, _HASH_OFFSET) & (hash_size - 1)
        while table[i][4] != 0xFFFFFFFF:
            i = (i + 1) & (hash_size - 1)
        table[i] = (hash_string(name, _HASH_A), hash_string(name, _HASH_B), 0, 0, block_index)
    hash_raw = b"".join(struct.pack("<IIHHI", *e) for e in table)
    block_raw = b"".join(struct.pack("<IIII", *b) for b in blocks)
    hash_offset = header_size + len(body)
    block_offset = hash_offset + len(hash_raw)
    archive_size = block_offset + len(block_raw)
    header = struct.pack("<4sIIHHIIII", b"MPQ\x1a", header_size, archive_size, 0, sector_shift,
                         hash_offset, block_offset, hash_size, len(blocks))
    with open(path, "wb") as f:
        f.write(header)
        f.write(body)
        f.write(encrypt(hash_raw, hash_string("(hash table)", _HASH_KEY)))
        f.write(encrypt(block_raw, hash_string("(block table)", _HASH_KEY)))


def _decompress(sector: bytes) -> bytes:
    mask = sector[0]
    data = sector[1:]
    if mask & 0x10:
        data = bz2.decompress(data)
        mask &= ~0x10
    if mask & 0x02:
        data = zlib.decompress(data)
        mask &= ~0x02
    if mask:
        raise NotImplementedError("compression MPQ non geree (masque %#x)" % mask)
    return data


class MPQArchive:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self._raw = f.read()
        self._base = self._find_header()
        (magic, header_size, _archive_size, _fmt, shift, hash_off, block_off, n_hash,
         n_block) = struct.unpack_from("<4sIIHHIIII", self._raw, self._base)
        self.sector_size = 512 << shift
        hash_raw = decrypt(self._read_at(hash_off, n_hash * 16), hash_string("(hash table)", _HASH_KEY))
        block_raw = decrypt(self._read_at(block_off, n_block * 16), hash_string("(block table)", _HASH_KEY))
        self._hash_table = [struct.unpack_from("<IIHHI", hash_raw, 16 * i) for i in range(n_hash)]
        self._block_table = [struct.unpack_from("<IIII", block_raw, 16 * i) for i in range(n_block)]

    def _find_header(self) -> int:
        # A .w3x map often starts with a 512-byte "HM3W" header.
        for off in range(0, min(len(self._raw), 1 << 20), 512):
            if self._raw[off:off + 4] == b"MPQ\x1a":
                return off
        raise ValueError("en-tete MPQ introuvable")

    def _read_at(self, offset: int, size: int) -> bytes:
        start = self._base + offset
        return self._raw[start:start + size]

    def _block_of(self, name: str):
        a, b = hash_string(name, _HASH_A), hash_string(name, _HASH_B)
        for hash_a, hash_b, _locale, _platform, block_index in self._hash_table:
            if hash_a == a and hash_b == b and block_index < len(self._block_table):
                return self._block_table[block_index]
        return None

    def has_file(self, name: str) -> bool:
        return self._block_of(name) is not None

    def list_files(self) -> list:
        """The names of the (listfile), one per line (a name may hold spaces: "Water Elemental.mdx")."""
        data = self.read_file("(listfile)") or b""
        return [n for n in data.decode("latin1").replace("\r", "\n").split("\n") if n]

    def unlisted(self) -> int:
        """How many files of the archive the (listfile) does not name: a copy of the map would lose them."""
        names = self.list_files() + ["(listfile)", "(attributes)", "(signature)"]
        known = {(hash_string(n, _HASH_A), hash_string(n, _HASH_B)) for n in names}
        return sum((e[0], e[1]) not in known for e in self._hash_table
                   if e[4] < len(self._block_table) and self._block_table[e[4]][3] & _EXISTS)

    def read_file(self, name: str) -> bytes | None:
        block = self._block_of(name)
        if block is None:
            return None
        offset, archived_size, size, flags = block
        if not flags & _EXISTS:
            return None
        if flags & _IMPLODE:
            raise NotImplementedError("MPQ file with PKWARE (implode) compression: not supported")
        raw = self._read_at(offset, archived_size)
        key = 0
        if flags & _ENCRYPTED:
            key = hash_string(name.replace("/", "\\").split("\\")[-1], _HASH_KEY)
            if flags & _FIX_KEY:
                key = ((key + offset) ^ size) & 0xFFFFFFFF
        if flags & _SINGLE_UNIT:
            data = decrypt(raw, key) if flags & _ENCRYPTED else raw
            if flags & _COMPRESS and size > archived_size:
                data = _decompress(data)
            return data
        n_sectors = (size + self.sector_size - 1) // self.sector_size
        table_len = 4 * (n_sectors + 1 + (1 if flags & _SECTOR_CRC else 0))
        table = raw[:table_len]
        if flags & _ENCRYPTED:
            table = decrypt(table, (key - 1) & 0xFFFFFFFF)
        positions = struct.unpack("<%dI" % (len(table) // 4), table)
        parts = []
        left = size
        for i in range(n_sectors):
            sector = raw[positions[i]:positions[i + 1]]
            if flags & _ENCRYPTED:
                sector = decrypt(sector, (key + i) & 0xFFFFFFFF)
            if flags & _COMPRESS and len(sector) < min(self.sector_size, left):
                sector = _decompress(sector)
            parts.append(sector)
            left -= len(sector)
        return b"".join(parts)
