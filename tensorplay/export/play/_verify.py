"""Self-verifying ``.play`` archive inspection and multi-bucket shared-weight packaging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

from ._container import PlayFormatError, PlayReader, PlayWriter
from .constants import (
    DEFAULT_PAGE_ALIGNMENT,
    FLAG_FAT_BINARY,
    FLAG_SHA256_INDEXED,
    FLAG_ZERO_PICKLE,
)


VERIFY_SCHEMA = "tensorplay.play.verify/v1"
MULTI_BUCKET_SCHEMA = "tensorplay.play.multi-bucket/v1"


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _host_play_abi_arch() -> tuple[str, str]:
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return "linux-aarch64", "aarch64"
    return "linux-x86_64", "x86_64"


def save_multi_bucket_play(
    path: str | Path,
    *,
    model_name: str,
    weights: Mapping[str, bytes | bytearray | memoryview],
    buckets: Mapping[str, Mapping[str, Any]],
    shared_pool_bytes: int = 0,
    numerical_contract: Mapping[str, Any] | None = None,
    target_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
    native_constant_order: Sequence[str] | None = None,
    native_input_shapes: Sequence[Sequence[int]] | None = None,
    native_output_shapes: Sequence[Sequence[int]] | None = None,
    page_alignment: int = DEFAULT_PAGE_ALIGNMENT,
) -> dict[str, Any]:
    """Write a self-verifying multi-bucket ``.play`` container sharing one weight arena.

    Every weight blob is stored once in the page-aligned content-addressed arena
    and referenced across all shape buckets.  When a native ``edge_cpp`` binary
    plus ``native_constant_order`` is provided, also emits standard C11
    ``PlayRuntime`` (``models[model_name].targets``) descriptors with a single
    4KB-aligned ``weights_blob`` for zero-Python ``mmap`` execution via
    ``tp_play_open`` / ``tp_play_run``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PlayWriter(out_path, page_alignment=page_alignment) as writer:
        weight_index: dict[str, dict[str, Any]] = {}
        for wname, wbytes in sorted(weights.items()):
            digest = writer.add_blob(
                wbytes,
                media_type="application/x-tensorplay-weight",
                alignment=page_alignment,
            )
            weight_index[wname] = {"sha256": digest, "nbytes": len(wbytes)}

        # Optional consolidated 4KB-aligned weights_blob for C11 PlayRuntime zero-copy mmap.
        weights_blob_digest: str | None = None
        constant_slots: list[dict[str, Any]] = []
        if native_constant_order:
            packed = bytearray()
            for cname in native_constant_order:
                raw = bytes(weights[cname])
                pad = (-len(packed)) % 64
                if pad:
                    packed.extend(b"\x00" * pad)
                off = len(packed)
                packed.extend(raw)
                constant_slots.append(
                    {
                        "name": cname,
                        "role": "constant",
                        "dtype_code": 0,
                        "device": "cpu",
                        "itemsize": 1,
                        "shape": [len(raw)],
                        "stride": [1],
                        "offset": off,
                        "nbytes": len(raw),
                    }
                )
            weights_blob_digest = writer.add_blob(
                bytes(packed),
                media_type="application/x-tensorplay-weights-arena",
                alignment=page_alignment,
            )

        targets_manifest: dict[str, dict[str, Any]] = {}
        play_runtime_targets: list[dict[str, Any]] = []
        host_abi, host_arch = _host_play_abi_arch()

        flags = FLAG_SHA256_INDEXED | FLAG_ZERO_PICKLE
        if target_artifacts:
            if len(target_artifacts) > 1:
                flags |= FLAG_FAT_BINARY
            for tname, tinfo in sorted(target_artifacts.items()):
                entry = dict(tinfo)
                bin_digest: str | None = None
                if "binary_bytes" in entry:
                    bdata = entry.pop("binary_bytes")
                    bin_digest = writer.add_blob(
                        bdata,
                        media_type="application/x-tensorplay-native-bin",
                        alignment=page_alignment,
                    )
                    entry["binary_sha256"] = bin_digest
                    entry["binary_nbytes"] = len(bdata)
                targets_manifest[tname] = entry

                has_builtin = bool(entry.get("builtin_kernel"))
                if (bin_digest is not None or has_builtin) and native_constant_order is not None:
                    slots: list[dict[str, Any]] = []
                    for idx, sh in enumerate(native_input_shapes or ()):
                        sh_l = [int(d) for d in sh]
                        st_l = [1] * len(sh_l)
                        for k in range(len(sh_l) - 2, -1, -1):
                            st_l[k] = st_l[k + 1] * max(1, sh_l[k + 1])
                        nbytes = 4
                        for d in sh_l:
                            nbytes *= d
                        slots.append(
                            {
                                "name": f"input_{idx}",
                                "role": "input",
                                "dtype_code": 6,
                                "device": "cpu",
                                "itemsize": 4,
                                "shape": sh_l,
                                "stride": st_l,
                                "nbytes": nbytes,
                            }
                        )
                    for idx, sh in enumerate(native_output_shapes or ()):
                        sh_l = [int(d) for d in sh]
                        st_l = [1] * len(sh_l)
                        for k in range(len(sh_l) - 2, -1, -1):
                            st_l[k] = st_l[k + 1] * max(1, sh_l[k + 1])
                        nbytes = 4
                        for d in sh_l:
                            nbytes *= d
                        slots.append(
                            {
                                "name": f"output_{idx}",
                                "role": "output",
                                "dtype_code": 6,
                                "device": "cpu",
                                "itemsize": 4,
                                "shape": sh_l,
                                "stride": st_l,
                                "nbytes": nbytes,
                            }
                        )
                    slots.extend(constant_slots)
                    meta_bytes = json.dumps(
                        {"slots": slots}, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                    meta_digest = writer.add_blob(
                        meta_bytes,
                        media_type="application/json",
                        alignment=64,
                    )
                    target_rec: dict[str, Any] = {
                        "id": tname,
                        "abi": entry.get("abi", host_abi),
                        "device_type": entry.get("device_type", "cpu"),
                        "arch": entry.get("arch", host_arch),
                        "priority": int(entry.get("priority", 80)),
                        "entry_so": bin_digest or "",
                        "metadata_blob": meta_digest,
                        "weights_blob": weights_blob_digest or "",
                        "external_weights": False,
                    }
                    if has_builtin:
                        target_rec["builtin_kernel"] = str(entry["builtin_kernel"])
                    play_runtime_targets.append(target_rec)

        bucket_index = {str(k): dict(v) for k, v in sorted(buckets.items())}
        abi_contract_payload = {
            "schema": MULTI_BUCKET_SCHEMA,
            "model_name": model_name,
            "weights": weight_index,
            "buckets": bucket_index,
            "shared_pool_bytes": int(shared_pool_bytes),
            "numerical_contract": dict(numerical_contract or {}),
            "targets": targets_manifest,
        }
        abi_contract_sha256 = _canonical_sha256(abi_contract_payload)

        manifest: dict[str, Any] = {
            "model_name": model_name,
            "multi_bucket": {
                **abi_contract_payload,
                "abi_contract_sha256": abi_contract_sha256,
            },
            "targets": targets_manifest,
        }
        if play_runtime_targets:
            manifest["models"] = {
                model_name: {
                    "targets": play_runtime_targets,
                }
            }
        writer.finalize(manifest, flags=flags)
        dedup_saved = writer.dedup_saved_bytes

    return {
        "path": str(out_path),
        "abi_contract_sha256": abi_contract_sha256,
        "weight_count": len(weight_index),
        "bucket_count": len(bucket_index),
        "shared_pool_bytes": int(shared_pool_bytes),
        "dedup_saved_bytes": dedup_saved,
    }


def verify_play_archive(path: str | Path) -> dict[str, Any]:
    """Perform full independent verification of a ``.play`` archive.

    Checks:
      1. Fixed 64-byte header magic, size, and manifest CRC32.
      2. Every payload blob's SHA-256 digest, declared alignment, and non-overlap.
      3. Independent re-derivation of ``multi_bucket.abi_contract_sha256`` when present.
    """
    errors: list[str] = []
    blob_count = 0
    abi_verified: bool | None = None
    manifest_summary: dict[str, Any] = {}

    try:
        with PlayReader(path) as reader:
            blob_count = reader.verify_all_blobs()
            spans: list[tuple[int, int, str]] = []
            for digest, info in reader.manifest.get("blobs", {}).items():
                off = int(info["offset"])
                size = int(info["size"])
                align = int(info.get("alignment", 1))
                if align > 1 and (off % align) != 0:
                    errors.append(
                        f"blob {digest[:12]} offset {off} not aligned to {align}"
                    )
                if off + size > reader.header.manifest_offset:
                    errors.append(
                        f"blob {digest[:12]} [{off},{off + size}) overlaps manifest at {reader.header.manifest_offset}"
                    )
                spans.append((off, off + size, digest))

            spans.sort()
            for i in range(1, len(spans)):
                prev_start, prev_end, prev_d = spans[i - 1]
                cur_start, _, cur_d = spans[i]
                if cur_start < prev_end:
                    errors.append(
                        f"overlapping payload blobs {prev_d[:12]} and {cur_d[:12]} at byte {cur_start}"
                    )

            blobs_table = reader.manifest.get("blobs", {})
            for mname, mentry in reader.manifest.get("models", {}).items():
                if not isinstance(mentry, dict):
                    continue
                for trec in mentry.get("targets", ()):
                    if not isinstance(trec, dict):
                        continue
                    dsha = trec.get("delegate_blob")
                    if dsha and dsha not in blobs_table:
                        errors.append(
                            f"missing delegate_blob for model {mname!r} target {trec.get('id')!r}"
                        )

            mb = reader.manifest.get("multi_bucket")
            if isinstance(mb, dict):
                recorded = str(mb.get("abi_contract_sha256", ""))
                recomputed = _canonical_sha256(
                    {k: v for k, v in mb.items() if k != "abi_contract_sha256"}
                )
                if recorded != recomputed:
                    abi_verified = False
                    errors.append(
                        f"abi_contract_sha256 mismatch: recorded={recorded} recomputed={recomputed}"
                    )
                else:
                    abi_verified = True
                # Verify every referenced weight and target binary exists in blob table.
                blobs_table = reader.manifest.get("blobs", {})
                for wname, winfo in mb.get("weights", {}).items():
                    if winfo.get("sha256") not in blobs_table:
                        errors.append(f"missing weight blob for {wname!r}")
                for tname, tinfo in mb.get("targets", {}).items():
                    bsha = tinfo.get("binary_sha256")
                    if bsha and bsha not in blobs_table:
                        errors.append(f"missing target binary blob for {tname!r}")

            manifest_summary = {
                "format": reader.manifest.get("format"),
                "version": reader.manifest.get("version"),
                "model_name": reader.manifest.get("model_name"),
                "file_size": reader.header.total_file_size,
                "page_alignment": reader.header.page_alignment,
            }
    except (OSError, PlayFormatError, ValueError) as exc:
        errors.append(str(exc))

    return {
        "schema": VERIFY_SCHEMA,
        "ok": not errors,
        "path": str(path),
        "blob_count": blob_count,
        "abi_contract_verified": abi_verified,
        "manifest": manifest_summary,
        "errors": errors,
    }


__all__ = [
    "MULTI_BUCKET_SCHEMA",
    "VERIFY_SCHEMA",
    "save_multi_bucket_play",
    "verify_play_archive",
]
