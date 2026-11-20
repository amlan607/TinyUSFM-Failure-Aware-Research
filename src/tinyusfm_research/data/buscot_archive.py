"""Permitted selective acquisition of the official public BUS-CoT v1 ZIP.

No code executes on import. HTTP ranges retrieve original members, with ZIP CRC and
SHA-256 checks; the entire 6.94 GB archive is not represented as downloaded/hashed.
No credentials, mirror fallback, restriction bypass or image transformation is used.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

API = "https://api.figshare.com/v2/articles/30838715"
DOI = "https://doi.org/10.6084/m9.figshare.30838715.v1"
MEMBER_ROOT = "BUSCoT/BUS-Expert/"
METADATA = {
    "BUSCoT/DatasetFiles/BUS-Expert_dataset.json": "metadata/BUS-Expert_dataset.json",
    "BUSCoT/DatasetFiles/lesion_dataset.json": "metadata/lesion_dataset.json",
    "BUSCoT/README.md": "metadata/README.md",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe archive member path")
    return path


def write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing artifact differs: {path.name}; overwrite refused")
        return
    with path.open("xb") as stream:
        stream.write(payload)


def json_once(path: Path, value) -> None:
    write_once(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


class PublicRanges(io.RawIOBase):
    """A bounded ZIP index reader; every request must return the exact requested range."""

    def __init__(self, url: str, size: int, *, max_bytes: int = 1024**3):
        if not url.startswith("https://") or type(size) is not int or size <= 0:
            raise ValueError("Require HTTPS and a verified positive archive size")
        self.url, self.size, self.position = url, size, 0
        self.max_bytes, self.transferred = max_bytes, 0
        self._lock = threading.Lock()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (
            offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        )
        if self.position < 0:
            raise ValueError("Negative archive position")
        return self.position

    def read(self, n=-1):
        n = self.size - self.position if n < 0 else min(n, self.size - self.position)
        if n <= 0:
            return b""
        result = self.fetch(self.position, n)
        self.position += len(result)
        return result

    def fetch(self, start: int, length: int) -> bytes:
        if start < 0 or length <= 0 or start + length > self.size or length > 32 * 1024**2:
            raise ValueError("Range exceeds bounded archive limits")
        with self._lock:
            if self.transferred + length > self.max_bytes:
                raise ValueError("Acquisition byte budget exceeded")
            self.transferred += length  # Reserve before concurrent transfer.
        expected = f"bytes {start}-{start + length - 1}/{self.size}"
        for attempt in range(3):
            try:
                request = urllib.request.Request(
                    self.url,
                    headers={
                        "Range": f"bytes={start}-{start + length - 1}",
                        "Accept-Encoding": "identity",
                    },
                )
                with urllib.request.urlopen(request, timeout=40) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(
                            "Server did not honor exact HTTP range; bulk fallback refused"
                        )
                    payload = response.read(length + 1)
                    if len(payload) != length:
                        raise ValueError("Truncated/oversized HTTP range")
                    return payload
            except urllib.error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
            except (TimeoutError, urllib.error.URLError):
                if attempt == 2:
                    raise
            time.sleep(attempt + 1)
        raise RuntimeError("Unreachable transfer state")


def member_info(info: zipfile.ZipInfo) -> dict:
    return {
        "name": info.filename,
        "size": info.file_size,
        "compressed_size": info.compress_size,
        "offset": info.header_offset,
        "crc32": info.CRC,
        "method": info.compress_type,
        "flags": info.flag_bits,
    }


def decode_member(block: bytes, info: dict) -> bytes:
    """Validate local ZIP header and decompressed bytes against central-directory identity."""
    if len(block) < 30 or block[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    fields = struct.unpack("<4s5H3I2H", block[:30])
    flags, method, name_length, extra_length = fields[2], fields[3], fields[-2], fields[-1]
    if flags & 1 or flags != info["flags"] or method != info["method"] or method not in {0, 8}:
        raise ValueError("Encrypted, unsupported or inconsistent ZIP member")
    name = block[30 : 30 + name_length].decode("utf-8" if flags & 0x800 else "cp437")
    safe_member(name)
    if name != info["name"]:
        raise ValueError("Local and central archive filenames differ")
    start = 30 + name_length + extra_length
    compressed = block[start : start + info["compressed_size"]]
    if len(compressed) != info["compressed_size"] or info["size"] > 64 * 1024**2:
        raise ValueError("Truncated or excessive member")
    if method == 8:
        decoder = zlib.decompressobj(-15)
        payload = decoder.decompress(compressed, info["size"] + 1)
        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
            raise ValueError("Invalid/truncated deflate member")
    else:
        payload = compressed
    if len(payload) != info["size"] or zlib.crc32(payload) != info["crc32"]:
        raise ValueError("Member size/CRC check failed")
    return payload


def fetch_member(source: PublicRanges, info: dict, destination: Path) -> dict:
    safe_member(info["name"])
    if destination.exists():
        payload = destination.read_bytes()
        if len(payload) != info["size"] or zlib.crc32(payload) != info["crc32"]:
            raise ValueError("Existing local member differs from official ZIP; overwrite refused")
        reused = True
    else:
        # A little slack covers local extra fields without a second HTTP header request.
        size = 30 + len(info["name"].encode("utf-8")) + 1024 + info["compressed_size"]
        size = min(size, source.size - info["offset"])
        block = source.fetch(info["offset"], size)
        if len(block) >= 30:
            fields = struct.unpack("<4s5H3I2H", block[:30])
            needed = 30 + fields[-2] + fields[-1] + info["compressed_size"]
            if needed > len(block):
                block += source.fetch(info["offset"] + len(block), needed - len(block))
        payload = decode_member(block, info)
        write_once(destination, payload)
        reused = False
    return {
        "member": info["name"],
        "path": str(destination),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "crc_verified": True,
        "reused": reused,
    }


def candidate_members(metadata: dict, index: dict) -> tuple[list[str], dict]:
    names, totals = set(METADATA), {}
    for image_id, record in metadata.items():
        modality = record.get("modality")
        totals[modality] = totals.get(modality, 0) + 1
        if modality != "Doppler":
            continue
        if not re.fullmatch(r"\d{6}", image_id):
            raise ValueError("Unrecognized image ID; never invent a filename mapping")
        for key in ("raw_image", "cropped_image"):
            relative = record.get("image_file", {}).get(key)
            if not isinstance(relative, str) or not relative:
                continue
            safe_member(relative)
            names.add(MEMBER_ROOT + relative)
        prefix = MEMBER_ROOT + image_id + "/" + image_id + "@"
        names.update(
            name
            for name in index
            if name.startswith(prefix) and re.fullmatch(r"\d+\.png", name[len(prefix) :])
        )
    return sorted(names), totals


def acquire(root: Path, directory: Path, *, index_only=False, workers=4) -> dict:
    root = root.resolve(strict=True)
    directory = (root / directory).resolve()
    if not directory.is_relative_to(root / "data" / "raw"):
        raise ValueError("Acquired source files must stay under project data/raw/")
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API, timeout=30) as response:
        release = json.loads(response.read(2 * 1024**2))
    if (
        release.get("id") != 30838715
        or release.get("version") != 1
        or not release.get("is_public")
        or release.get("download_disabled")
        or release.get("is_embargoed")
    ):
        raise ValueError("Pinned official public v1 release is unavailable; no access bypass")
    artifact = next(file for file in release["files"] if file["id"] == 60240116)
    json_once(directory / "metadata" / "figshare_release.json", release)
    source = PublicRanges(artifact["download_url"], artifact["size"])
    index_path = directory / "metadata" / "archive_index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        with zipfile.ZipFile(source) as archive:
            infos = archive.infolist()
            if len({info.filename for info in infos}) != len(infos):
                raise ValueError("Duplicate archive paths require investigation")
            index = {info.filename: member_info(info) for info in infos}
        json_once(index_path, index)
    for name, local in METADATA.items():
        fetch_member(source, index[name], directory / local)
    metadata = json.loads(
        (directory / "metadata/BUS-Expert_dataset.json").read_text(encoding="utf-8")
    )
    selected, totals = candidate_members(metadata, index)
    candidates = {
        key: value for key, value in metadata.items() if value.get("modality") == "Doppler"
    }
    plan = {
        "source_doi": DOI,
        "official_archive_bytes": artifact["size"],
        "official_archive_md5_not_locally_verified": artifact["computed_md5"],
        "metadata_sha256": sha256(directory / "metadata/BUS-Expert_dataset.json"),
        "total_records": len(metadata),
        "modality_counts": totals,
        "candidate_records": len(candidates),
        "candidate_patient_id_values": len({r.get("patient_id") for r in candidates.values()}),
        "selected_members": len(selected),
        "missing_members": [name for name in selected if name not in index],
        "selected_compressed_bytes": sum(
            index[name]["compressed_size"] for name in selected if name in index
        ),
        "selected_uncompressed_bytes": sum(
            index[name]["size"] for name in selected if name in index
        ),
        "primary_cohort_approved": False,
    }
    json_once(directory / "metadata" / "candidate_acquisition_plan.json", plan)
    print(json.dumps({"plan": plan, "index_only": index_only}), flush=True)
    if index_only:
        return plan
    tasks = [
        (index[name], directory / "assets" / safe_member(name))
        for name in selected
        if name in index and name not in METADATA
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch_member, source, info, path) for info, path in tasks]
        results = []
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            if len(results) % 100 == 0:
                print(json.dumps({"members_completed": len(results), "of": len(tasks)}), flush=True)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_doi": DOI,
        "mode": "official_selective_member_acquisition",
        "whole_archive_downloaded": False,
        "request_bytes_reserved_including_reused_index": source.transferred,
        "assets": sorted(results, key=lambda r: r["member"]),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    json_once(directory / "metadata" / f"acquisition_{stamp}.json", report)
    print(
        json.dumps({"members_verified": len(results), "transferred_bytes": source.transferred}),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    acquire(args.project_root, args.directory, index_only=args.index_only, workers=args.workers)


if __name__ == "__main__":
    main()
