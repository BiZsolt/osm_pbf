#!/usr/bin/env python3
"""
cache_creator.py — Offline Precomputed Remoteness Tile Generator (v2)

Features:
  - Fast pure-Python .osm.pbf node parser with early stop on Sort.Type_then_ID extracts
  - Optional .places.gz intermediate cache (parse 30 GB continent PBF once, iterate in seconds)
  - Uses OSM `population` tag when present (fixes small towns tagged as place=city)
  - Population-scaled urban footprint radius (eliminates artificial rings around Paris, etc.)
  - Geofabrik .poly boundary support + coastal/border data-mask (bucket 15 = transparent NO DATA)
  - Zoom 8 default (~0.4-0.5 km/cell in Europe & US), 256x256 tiles, 4-bit quantized (0..14 distances, 15 = no data)
  - Uses numpy + scipy.spatial.cKDTree for fast continent-scale builds (with pure-Python fallback)
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = True


# ==============================================================================
#  CONSTANTS & TIER DEFINITIONS
# ==============================================================================

EARTH_RADIUS_KM = 6371.0
TILE_SIZE = 256
NO_DATA_BUCKET = 15

# 14 thresholds -> 15 distance buckets (0..14); bucket 15 is reserved for NO DATA (transparent)
THRESHOLDS_KM: List[float] = [
    0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0,
    15.0, 20.0, 30.0, 45.0, 65.0, 95.0, 140.0
]

PLACE_TO_TIER: Dict[bytes, int] = {
    b"isolated_dwelling": 0,
    b"farm": 0,
    b"hamlet": 1,
    b"village": 2,
    b"town": 3,
    b"city": 4,
}

TIER_LABELS: List[str] = [
    "All settlements (incl. farms)",
    "Hamlets & above",
    "Villages & above",
    "Towns & above",
    "Cities only (100k+)",
]

POP_INT_RE = re.compile(r"(\d+)")


# ==============================================================================
#  POPULATION PARSING & TIER / RADIUS CLASSIFICATION
# ==============================================================================

def parse_population(raw: bytes) -> Optional[int]:
    if not raw:
        return None
    s = raw.decode("utf-8", errors="ignore").strip()
    # Remove common thousand separators (spaces, commas, underscores, dots when 3-grouped)
    cleaned = re.sub(r"[,\s_\u00a0]", "", s)
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", cleaned):
        cleaned = cleaned.replace(".", "")
    m = POP_INT_RE.search(cleaned)
    if not m:
        return None
    val = int(m.group(1))
    return val if val > 0 else None


def classify_settlement(
    place_tier: int,
    pop: Optional[int],
    keep_untagged_cities: bool,
) -> Tuple[int, bool]:
    """Return (final_tier, was_demoted_from_city)."""
    if pop is not None:
        if pop >= 100_000:
            return 4, False
        if pop >= 2_000:
            return 3, (place_tier == 4)
        if pop >= 200:
            return 2, (place_tier == 4)
        if pop >= 20:
            return 1, (place_tier == 4)
        return 0, (place_tier == 4)

    if place_tier == 4 and not keep_untagged_cities:
        return 3, True
    return place_tier, False


def urban_radius_km(pop: Optional[int], density_per_km2: float) -> float:
    if pop is None or pop < 1000 or density_per_km2 <= 0:
        return 0.0
    r = math.sqrt(pop / (math.pi * density_per_km2))
    return min(15.0, r)


# ==============================================================================
#  PURE-PYTHON .osm.pbf PARSER (place + population on nodes)
# ==============================================================================

def _read_varint(buf: memoryview, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _zigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _signed64(n: int) -> int:
    return n - (1 << 64) if n >= (1 << 63) else n


def _skip_field(buf: memoryview, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        while buf[pos] & 0x80:
            pos += 1
        return pos + 1
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_stringtable(buf: memoryview) -> List[bytes]:
    strings: List[bytes] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            strings.append(bytes(buf[pos:pos + length]))
            pos += length
        else:
            pos = _skip_field(buf, pos, wire_type)
    return strings


def _parse_dense_nodes(
    buf: memoryview,
    place_sid: int,
    pop_sid: int,
    target_val_sids: Dict[int, int],
    strings: List[bytes],
    granularity: int,
    lat_offset: int,
    lon_offset: int,
    bbox: Optional[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, int, Optional[int]]]:
    lats_buf = None
    lons_buf = None
    kv_buf = None

    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 2:
            length, pos = _read_varint(buf, pos)
            sub = buf[pos:pos + length]
            pos += length
            if field_num == 8:
                lats_buf = sub
            elif field_num == 9:
                lons_buf = sub
            elif field_num == 10:
                kv_buf = sub
        else:
            pos = _skip_field(buf, pos, wire_type)

    if kv_buf is None or lats_buf is None or lons_buf is None:
        return []

    matches: Dict[int, Tuple[int, Optional[int]]] = {}
    node_idx = 0
    kv_pos = 0
    kv_end = len(kv_buf)

    cur_place: Optional[int] = None
    cur_pop: Optional[int] = None

    while kv_pos < kv_end:
        k, kv_pos = _read_varint(kv_buf, kv_pos)
        if k == 0:
            if cur_place is not None:
                matches[node_idx] = (cur_place, cur_pop)
                cur_place = None
                cur_pop = None
            else:
                cur_pop = None
            node_idx += 1
            continue
        v, kv_pos = _read_varint(kv_buf, kv_pos)
        if k == place_sid and v in target_val_sids:
            cur_place = target_val_sids[v]
        elif pop_sid >= 0 and k == pop_sid:
            cur_pop = parse_population(strings[v])

    if not matches:
        return []

    max_idx = max(matches)
    results: List[Tuple[float, float, int, Optional[int]]] = []
    lat_acc = 0
    lon_acc = 0
    lp = 0
    op = 0
    le = len(lats_buf)
    oe = len(lons_buf)
    idx = 0

    while idx <= max_idx and lp < le and op < oe:
        dlat, lp = _read_varint(lats_buf, lp)
        dlon, op = _read_varint(lons_buf, op)
        lat_acc += _zigzag(dlat)
        lon_acc += _zigzag(dlon)
        m = matches.get(idx)
        if m is not None:
            lat = 1e-9 * (lat_offset + granularity * lat_acc)
            lon = 1e-9 * (lon_offset + granularity * lon_acc)
            if bbox is None or (bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]):
                results.append((lat, lon, m[0], m[1]))
        idx += 1

    return results


def _parse_single_node(
    buf: memoryview,
    place_sid: int,
    pop_sid: int,
    target_val_sids: Dict[int, int],
    strings: List[bytes],
    granularity: int,
    lat_offset: int,
    lon_offset: int,
    bbox: Optional[Tuple[float, float, float, float]],
) -> Optional[Tuple[float, float, int, Optional[int]]]:
    keys: List[int] = []
    vals: List[int] = []
    lat_raw = 0
    lon_raw = 0

    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 2:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                sub_end = pos + length
                while pos < sub_end:
                    v, pos = _read_varint(buf, pos)
                    keys.append(v)
            else:
                v, pos = _read_varint(buf, pos)
                keys.append(v)
        elif field_num == 3:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                sub_end = pos + length
                while pos < sub_end:
                    v, pos = _read_varint(buf, pos)
                    vals.append(v)
            else:
                v, pos = _read_varint(buf, pos)
                vals.append(v)
        elif field_num == 8 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            lat_raw = _zigzag(v)
        elif field_num == 9 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            lon_raw = _zigzag(v)
        else:
            pos = _skip_field(buf, pos, wire_type)

    place_tier = None
    pop = None
    for k, v in zip(keys, vals):
        if k == place_sid and v in target_val_sids:
            place_tier = target_val_sids[v]
        elif pop_sid >= 0 and k == pop_sid:
            pop = parse_population(strings[v])

    if place_tier is None:
        return None

    lat = 1e-9 * (lat_offset + granularity * lat_raw)
    lon = 1e-9 * (lon_offset + granularity * lon_raw)
    if bbox is not None and not (bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]):
        return None
    return (lat, lon, place_tier, pop)


def _group_has_nodes(grp: memoryview) -> bool:
    """Quick peek whether a PrimitiveGroup contains Node (1) or DenseNodes (2)."""
    gp = 0
    ge = len(grp)
    while gp < ge:
        tag, gp = _read_varint(grp, gp)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num in (1, 2):
            return True
        gp = _skip_field(grp, gp, wire_type)
    return False


def _parse_primitive_block(
    raw_blob: bytes,
    bbox: Optional[Tuple[float, float, float, float]],
) -> Tuple[bool, List[Tuple[float, float, int, Optional[int]]]]:
    """Returns (has_any_node_group, extracted_places)."""
    mv = memoryview(raw_blob)
    st_buf = None
    groups: List[memoryview] = []
    granularity = 100
    lat_offset = 0
    lon_offset = 0

    pos = 0
    end = len(mv)
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            st_buf = mv[pos:pos + length]
            pos += length
        elif field_num == 2 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            groups.append(mv[pos:pos + length])
            pos += length
        elif field_num == 17 and wire_type == 0:
            granularity, pos = _read_varint(mv, pos)
        elif field_num == 19 and wire_type == 0:
            v, pos = _read_varint(mv, pos)
            lat_offset = _signed64(v)
        elif field_num == 20 and wire_type == 0:
            v, pos = _read_varint(mv, pos)
            lon_offset = _signed64(v)
        else:
            pos = _skip_field(mv, pos, wire_type)

    if not groups:
        return False, []

    has_nodes = any(_group_has_nodes(g) for g in groups)
    if not has_nodes or st_buf is None:
        return has_nodes, []

    strings = _parse_stringtable(st_buf)
    try:
        place_sid = strings.index(b"place")
    except ValueError:
        return True, []

    target_val_sids: Dict[int, int] = {}
    for sid, s in enumerate(strings):
        if s in PLACE_TO_TIER:
            target_val_sids[sid] = PLACE_TO_TIER[s]
    if not target_val_sids:
        return True, []

    try:
        pop_sid = strings.index(b"population")
    except ValueError:
        pop_sid = -1

    out: List[Tuple[float, float, int, Optional[int]]] = []
    for grp in groups:
        gp = 0
        ge = len(grp)
        while gp < ge:
            tag, gp = _read_varint(grp, gp)
            field_num = tag >> 3
            wire_type = tag & 7
            if field_num == 1 and wire_type == 2:
                length, gp = _read_varint(grp, gp)
                res = _parse_single_node(
                    grp[gp:gp + length], place_sid, pop_sid, target_val_sids,
                    strings, granularity, lat_offset, lon_offset, bbox
                )
                gp += length
                if res is not None:
                    out.append(res)
            elif field_num == 2 and wire_type == 2:
                length, gp = _read_varint(grp, gp)
                out.extend(_parse_dense_nodes(
                    grp[gp:gp + length], place_sid, pop_sid, target_val_sids,
                    strings, granularity, lat_offset, lon_offset, bbox
                ))
                gp += length
            else:
                gp = _skip_field(grp, gp, wire_type)
    return True, out


def _decompress_blob(blob_bytes: bytes) -> Optional[bytes]:
    mv = memoryview(blob_bytes)
    raw = None
    zdata = None
    pos = 0
    end = len(mv)
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            raw = bytes(mv[pos:pos + length])
            pos += length
        elif field_num == 3 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            zdata = mv[pos:pos + length]
            pos += length
        else:
            pos = _skip_field(mv, pos, wire_type)
    if raw is None and zdata is not None:
        raw = zlib.decompress(zdata)
    return raw


def _parse_blob_batch(
    args: Tuple[List[bytes], Optional[Tuple[float, float, float, float]]]
) -> Tuple[bool, List[Tuple[float, float, int, Optional[int]]]]:
    blobs, bbox = args
    any_nodes = False
    out: List[Tuple[float, float, int, Optional[int]]] = []
    for b in blobs:
        raw = _decompress_blob(b)
        if raw is None:
            continue
        has_n, pts = _parse_primitive_block(raw, bbox)
        if has_n:
            any_nodes = True
        if pts:
            out.extend(pts)
    return any_nodes, out


def _parse_blob_header(buf: bytes) -> Tuple[str, int]:
    mv = memoryview(buf)
    btype = ""
    datasize = 0
    pos = 0
    end = len(mv)
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            btype = bytes(mv[pos:pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 3 and wire_type == 0:
            datasize, pos = _read_varint(mv, pos)
        else:
            pos = _skip_field(mv, pos, wire_type)
    return btype, datasize


def extract_raw_places(
    input_paths: Sequence[Path],
    bbox: Optional[Tuple[float, float, float, float]],
    workers: int,
) -> List[Tuple[float, float, int, Optional[int]]]:
    """
    Extract raw (lat, lon, raw_place_tier, pop) from .osm.pbf or pre-saved .places.gz files.
    """
    raw_places: List[Tuple[float, float, int, Optional[int]]] = []

    for path in input_paths:
        if path.name.endswith(".places.gz") or path.suffix == ".gz":
            print(f"Loading cached places from {path.name}...")
            with gzip.open(path, "rt", encoding="utf-8") as gz:
                loaded = json.load(gz)
            for item in loaded:
                lat, lon, rtier, pop = item
                if bbox is None or (bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]):
                    raw_places.append((lat, lon, rtier, pop))
            print(f"  Loaded {len(raw_places):,} places.")
            continue

        fsize_mb = path.stat().st_size / (1024 * 1024)
        print(f"Reading {path.name} ({fsize_mb:.1f} MB)...")
        t0 = time.perf_counter()

        sorted_by_type = False
        blobs_read = 0
        count_here = 0
        stopped_early = False

        def iter_blobs():
            nonlocal sorted_by_type, blobs_read
            with open(path, "rb") as f:
                while True:
                    hdr_len_bytes = f.read(4)
                    if not hdr_len_bytes:
                        break
                    (hdr_len,) = struct.unpack(">I", hdr_len_bytes)
                    hdr_bytes = f.read(hdr_len)
                    btype, datasize = _parse_blob_header(hdr_bytes)
                    blob_bytes = f.read(datasize)
                    if btype == "OSMHeader":
                        raw_hdr = _decompress_blob(blob_bytes)
                        if raw_hdr and b"Sort.Type_then_ID" in raw_hdr:
                            sorted_by_type = True
                    elif btype == "OSMData":
                        blobs_read += 1
                        yield blob_bytes

        if workers > 1 and fsize_mb >= 5.0:
            CHUNK = 48
            batch: List[bytes] = []
            seen_nodes = False
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = []
                for blob in iter_blobs():
                    batch.append(blob)
                    if len(batch) >= CHUNK:
                        futures.append(pool.submit(_parse_blob_batch, (batch, bbox)))
                        batch = []

                    # Drain and check for Sort.Type_then_ID node->way transition
                    if len(futures) >= workers * 4:
                        for fut in list(futures):
                            has_n, pts = fut.result()
                            if has_n:
                                seen_nodes = True
                            elif sorted_by_type and seen_nodes:
                                stopped_early = True
                            if pts:
                                raw_places.extend(pts)
                                count_here += len(pts)
                        futures.clear()
                        print(f"\r  Parsed {blobs_read:,} blocks | places found: {count_here:,}", end="", flush=True)
                        if stopped_early:
                            break

                if not stopped_early and batch:
                    futures.append(pool.submit(_parse_blob_batch, (batch, bbox)))
                for fut in as_completed(futures):
                    _, pts = fut.result()
                    if pts:
                        raw_places.extend(pts)
                        count_here += len(pts)
        else:
            seen_nodes = False
            for blob in iter_blobs():
                raw = _decompress_blob(blob)
                if raw is None:
                    continue
                has_n, pts = _parse_primitive_block(raw, bbox)
                if has_n:
                    seen_nodes = True
                elif sorted_by_type and seen_nodes:
                    stopped_early = True
                    break
                if pts:
                    raw_places.extend(pts)
                    count_here += len(pts)
                if blobs_read % 200 == 0:
                    print(f"\r  Parsed {blobs_read:,} blocks | places found: {count_here:,}", end="", flush=True)

        note = " (early-stopped after nodes section)" if stopped_early else ""
        print(f"\r  Parsed {blobs_read:,} blocks{note} | places found: {count_here:,} in {time.perf_counter()-t0:.1f}s")

    return raw_places


# ==============================================================================
#  GEOFABRIK .poly PARSER & FAST VECTORIZED POINT-IN-POLYGON
# ==============================================================================

def parse_poly_file(poly_path: Path) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """Return (outer_rings, hole_rings) of (lon, lat) tuples from an Osmosis/Geofabrik .poly file."""
    lines = poly_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Invalid .poly file: {poly_path}")

    outers: List[List[Tuple[float, float]]] = []
    holes: List[List[Tuple[float, float]]] = []

    i = 1  # skip title line
    while i < len(lines):
        name = lines[i].strip()
        i += 1
        if not name or name == "END":
            continue
        is_hole = name.startswith("!")
        ring: List[Tuple[float, float]] = []
        while i < len(lines):
            ln = lines[i].strip()
            i += 1
            if ln == "END":
                break
            if not ln:
                continue
            parts = ln.split()
            if len(parts) >= 2:
                ring.append((float(parts[0]), float(parts[1])))
        if len(ring) >= 3:
            if is_hole:
                holes.append(ring)
            else:
                outers.append(ring)
    return outers, holes


def _ring_contains_points_np(ring: Sequence[Tuple[float, float]], lons: "np.ndarray", lats: "np.ndarray") -> "np.ndarray":
    inside = np.zeros(lons.shape, dtype=bool)
    n = len(ring)
    for idx in range(n):
        ax, ay = ring[idx]
        bx, by = ring[(idx + 1) % n]
        if ay == by:
            continue
        cond = (ay > lats) != (by > lats)
        if not np.any(cond):
            continue
        # Only evaluate division on crossing points
        lat_c = lats[cond]
        lon_c = lons[cond]
        x_int = (bx - ax) * (lat_c - ay) / (by - ay) + ax
        cross = lon_c < x_int
        inside_indices = np.flatnonzero(cond)
        inside[inside_indices[cross]] ^= True
    return inside


def _ring_contains_point_py(ring: Sequence[Tuple[float, float]], lon: float, lat: float) -> bool:
    inside = False
    n = len(ring)
    for idx in range(n):
        ax, ay = ring[idx]
        bx, by = ring[(idx + 1) % n]
        if (ay > lat) != (by > lat):
            if lon < (bx - ax) * (lat - ay) / (by - ay) + ax:
                inside = not inside
    return inside


def poly_contains_points_np(
    outers: Sequence[Sequence[Tuple[float, float]]],
    holes: Sequence[Sequence[Tuple[float, float]]],
    lons: "np.ndarray",
    lats: "np.ndarray",
) -> "np.ndarray":
    mask = np.zeros(lons.shape, dtype=bool)
    for ring in outers:
        mask |= _ring_contains_points_np(ring, lons, lats)
    for hole in holes:
        mask &= ~_ring_contains_points_np(hole, lons, lats)
    return mask


def poly_bbox(outers: Sequence[Sequence[Tuple[float, float]]]) -> Tuple[float, float, float, float]:
    """Return (south, west, north, east) of outer rings."""
    xs = [pt[0] for r in outers for pt in r]
    ys = [pt[1] for r in outers for pt in r]
    return min(ys), min(xs), max(ys), max(xs)


def tile_intersects_poly_bbox(tx: int, ty: int, zoom: int, ring_bboxes: Sequence[Tuple[float, float, float, float]]) -> bool:
    s, w, n, e = tile_bounds(tx, ty, zoom)
    for rs, rw, rn, re_ in ring_bboxes:
        if not (e < rw or w > re_ or n < rs or s > rn):
            return True
    return False


# ==============================================================================
#  COARSE SETTLEMENT PRESENCE HULL (trims missing neighbors & deep ocean)
# ==============================================================================

def build_filled_hull_mask(
    all_pts: Sequence[Tuple[float, float]],
    step_deg: float = 0.25,
) -> Optional[Tuple[int, int, int, int, float, set]]:
    """
    Builds a 0.25-deg settlement presence grid and flood-fills interior holes
    (Alps, Iceland ice cap, Lapland) while leaving external missing regions
    (e.g. unextracted Russia, open ocean) unmasked as outside.
    """
    if not all_pts:
        return None
    cells = set()
    min_ix = 10**9
    max_ix = -10**9
    min_iy = 10**9
    max_iy = -10**9

    for lat, lon in all_pts:
        ix = math.floor(lon / step_deg)
        iy = math.floor(lat / step_deg)
        cells.add((ix, iy))
        if ix < min_ix: min_ix = ix
        if ix > max_ix: max_ix = ix
        if iy < min_iy: min_iy = iy
        if iy > max_iy: max_iy = iy

    # Pad 1 cell outside bounding box for external BFS flood fill
    min_ix -= 1
    max_ix += 1
    min_iy -= 1
    max_iy += 1

    outside = set()
    q = deque([(min_ix, min_iy)])
    outside.add((min_ix, min_iy))
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if min_ix <= nx <= max_ix and min_iy <= ny <= max_iy:
                if (nx, ny) not in outside and (nx, ny) not in cells:
                    outside.add((nx, ny))
                    q.append((nx, ny))

    filled = set()
    for ix in range(min_ix, max_ix + 1):
        for iy in range(min_iy, max_iy + 1):
            if (ix, iy) not in outside:
                filled.add((ix, iy))

    return (min_ix, max_ix, min_iy, max_iy, step_deg, filled)


# ==============================================================================
#  PURE-PYTHON 3D KD-TREE FALLBACK
# ==============================================================================

class _PureKDNode:
    __slots__ = ("pt", "rad", "axis", "left", "right")

    def __init__(self, pt, rad, axis, left, right):
        self.pt = pt
        self.rad = rad
        self.axis = axis
        self.left = left
        self.right = right


def _build_pure_kdtree(items: List[Tuple[Tuple[float, float, float], float]], depth: int = 0) -> Optional[_PureKDNode]:
    if not items:
        return None
    axis = depth % 3
    items.sort(key=lambda it: it[0][axis])
    mid = len(items) >> 1
    return _PureKDNode(
        items[mid][0],
        items[mid][1],
        axis,
        _build_pure_kdtree(items[:mid], depth + 1),
        _build_pure_kdtree(items[mid + 1:], depth + 1),
    )


def _query_pure_kdtree_radius(
    root: Optional[_PureKDNode],
    qx: float, qy: float, qz: float,
    max_rad_km: float,
) -> float:
    if root is None:
        return math.inf
    best_eff = math.inf
    stack: List[Tuple[_PureKDNode, float]] = [(root, 0.0)]
    q = (qx, qy, qz)
    while stack:
        node, bound_chord = stack.pop()
        if bound_chord - max_rad_km >= best_eff:
            continue
        pt = node.pt
        dx = qx - pt[0]
        dy = qy - pt[1]
        dz = qz - pt[2]
        chord = math.sqrt(dx * dx + dy * dy + dz * dz)
        ratio = min(1.0, chord / (2.0 * EARTH_RADIUS_KM))
        arc = 2.0 * EARTH_RADIUS_KM * math.asin(ratio)
        eff = max(0.0, arc - node.rad)
        if eff < best_eff:
            best_eff = eff

        axis = node.axis
        diff = q[axis] - pt[axis]
        near, far = (node.left, node.right) if diff <= 0.0 else (node.right, node.left)
        if far is not None and (abs(diff) - max_rad_km) < best_eff:
            stack.append((far, abs(diff)))
        if near is not None:
            stack.append((near, 0.0))
    return best_eff


# ==============================================================================
#  COORDINATE MATH & TILE SELECTION
# ==============================================================================

def latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    n = 1 << zoom
    lat_c = max(-85.05112878, min(85.05112878, lat))
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat_c)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_bounds(tx: int, ty: int, zoom: int) -> Tuple[float, float, float, float]:
    n = 1 << zoom
    w = tx / n * 360.0 - 180.0
    e = (tx + 1) / n * 360.0 - 180.0
    n_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    s_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + 1) / n))))
    return s_lat, w, n_lat, e


def latlon_to_ecef_tuple(lat: float, lon: float) -> Tuple[float, float, float]:
    rlat = math.radians(lat)
    rlon = math.radians(lon)
    clat = math.cos(rlat)
    return (
        EARTH_RADIUS_KM * clat * math.cos(rlon),
        EARTH_RADIUS_KM * clat * math.sin(rlon),
        EARTH_RADIUS_KM * math.sin(rlat),
    )


def determine_active_tiles(
    tiers: Sequence[Sequence[Tuple[float, float]]],
    zoom: int,
    pad_tiles: int,
    poly_data: Optional[Tuple[list, list]],
) -> List[Tuple[int, int]]:
    n = 1 << zoom
    seed = set()
    for pts in tiers:
        for lat, lon in pts:
            seed.add(latlon_to_tile(lat, lon, zoom))

    if not seed:
        return []

    active = set(seed)
    xs = [t[0] for t in seed]
    ys = [t[1] for t in seed]

    # Fill enclosed 1-tile gaps (e.g., mountain/desert interior tiles with 0 settlements)
    for tx in range(min(xs), max(xs) + 1):
        for ty in range(min(ys), max(ys) + 1):
            if (tx, ty) not in active:
                nbrs = sum(1 for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)) if (tx + dx, ty + dy) in seed)
                if nbrs >= 3:
                    active.add((tx, ty))

    if pad_tiles > 0:
        padded = set(active)
        for tx, ty in active:
            for dx in range(-pad_tiles, pad_tiles + 1):
                for dy in range(-pad_tiles, pad_tiles + 1):
                    nx = (tx + dx) % n
                    ny = ty + dy
                    if 0 <= ny < n:
                        padded.add((nx, ny))
        active = padded

    if poly_data is not None:
        outers, _ = poly_data
        ring_bboxes = []
        for r in outers:
            rx = [p[0] for p in r]
            ry = [p[1] for p in r]
            ring_bboxes.append((min(ry), min(rx), max(ry), max(rx)))
        active = {t for t in active if tile_intersects_poly_bbox(t[0], t[1], zoom, ring_bboxes)}

    return sorted(active)


# ==============================================================================
#  TILE COMPUTATION WORKER
# ==============================================================================

_WORKER_TREES = None
_WORKER_RADII = None
_WORKER_MAX_RAD = None
_WORKER_ZOOM = 8
_WORKER_POLY = None
_WORKER_HULL = None
_WORKER_MASK_KM = 35.0


def _init_worker(tiers_ecef, tiers_radii, zoom: int, poly_data, hull_mask, mask_km: float):
    global _WORKER_TREES, _WORKER_RADII, _WORKER_MAX_RAD, _WORKER_ZOOM
    global _WORKER_POLY, _WORKER_HULL, _WORKER_MASK_KM

    _WORKER_ZOOM = zoom
    _WORKER_POLY = poly_data
    _WORKER_HULL = hull_mask
    _WORKER_MASK_KM = mask_km

    if HAS_SCIPY:
        _WORKER_TREES = [cKDTree(arr) if len(arr) > 0 else None for arr in tiers_ecef]
        _WORKER_RADII = tiers_radii
        _WORKER_MAX_RAD = [float(np.max(r)) if len(r) > 0 else 0.0 for r in tiers_radii]
    else:
        _WORKER_TREES = [
            _build_pure_kdtree(list(zip(tiers_ecef[t], tiers_radii[t]))) if len(tiers_ecef[t]) > 0 else None
            for t in range(5)
        ]
        _WORKER_RADII = tiers_radii
        _WORKER_MAX_RAD = [max(r) if r else 0.0 for r in tiers_radii]


def _compute_and_write_tile(args: Tuple[int, int, str]) -> Optional[Tuple[int, int, int]]:
    tx, ty, out_dir_str = args
    z = _WORKER_ZOOM
    n = 1 << z
    trees = _WORKER_TREES
    radii = _WORKER_RADII
    max_rad = _WORKER_MAX_RAD
    poly_data = _WORKER_POLY
    hull = _WORKER_HULL
    mask_km = _WORKER_MASK_KM

    if HAS_SCIPY:
        px = np.arange(TILE_SIZE, dtype=np.float64) + 0.5
        py = np.arange(TILE_SIZE, dtype=np.float64) + 0.5
        lons_deg_1d = ((tx + px / TILE_SIZE) / n) * 360.0 - 180.0
        merc_y = math.pi * (1.0 - 2.0 * (ty + py / TILE_SIZE) / n)
        lats_deg_1d = np.degrees(np.arctan(np.sinh(merc_y)))

        lons_2d = np.broadcast_to(lons_deg_1d[None, :], (TILE_SIZE, TILE_SIZE)).ravel()
        lats_2d = np.broadcast_to(lats_deg_1d[:, None], (TILE_SIZE, TILE_SIZE)).ravel()

        # 1. Coverage mask: .poly check first (fast skip if tile completely outside)
        valid_mask = np.ones(TILE_SIZE * TILE_SIZE, dtype=bool)
        if poly_data is not None:
            outers, holes = poly_data
            valid_mask &= poly_contains_points_np(outers, holes, lons_2d, lats_2d)
            if not np.any(valid_mask):
                return None

        # 2. ECEF coordinates for valid pixels (or all, then mask at end)
        lats_rad = np.radians(lats_deg_1d)
        lons_rad = np.radians(lons_deg_1d)
        cos_lat = np.cos(lats_rad)[:, None]
        sin_lat = np.sin(lats_rad)[:, None]
        cos_lon = np.cos(lons_rad)[None, :]
        sin_lon = np.sin(lons_rad)[None, :]

        X = (EARTH_RADIUS_KM * cos_lat * cos_lon).ravel()
        Y = (EARTH_RADIUS_KM * cos_lat * sin_lon).ravel()
        Z = np.broadcast_to(EARTH_RADIUS_KM * sin_lat, (TILE_SIZE, TILE_SIZE)).ravel()
        query_pts = np.column_stack((X, Y, Z))

        dists = [None] * 5
        running_min = np.full(TILE_SIZE * TILE_SIZE, np.inf, dtype=np.float64)
        thresh_arr = np.array(THRESHOLDS_KM, dtype=np.float64)

        for t in range(4, -1, -1):
            tree = trees[t]
            if tree is not None:
                # Use k>1 when settlements in this tier have urban radii > 0
                k = min(10, tree.n) if max_rad[t] > 0.0 else 1
                chord, idxs = tree.query(query_pts, k=k, workers=1)
                ratio = np.minimum(1.0, chord / (2.0 * EARTH_RADIUS_KM))
                arc = 2.0 * EARTH_RADIUS_KM * np.arcsin(ratio)
                if k > 1:
                    eff = np.maximum(0.0, arc - radii[t][idxs])
                    tier_dist = np.min(eff, axis=1)
                else:
                    tier_dist = np.maximum(0.0, arc - radii[t][idxs]) if max_rad[t] > 0.0 else arc
                running_min = np.minimum(running_min, tier_dist)
            dists[t] = running_min.copy()

        # 3. Apply border/coast data-coverage mask using Tier-0 distance + filled hull
        if mask_km > 0.0:
            # Pixels within mask_km of ANY settlement are valid
            near_any = dists[0] <= mask_km
            if hull is not None:
                min_ix, max_ix, min_iy, max_iy, step_deg, filled_set = hull
                ixs = np.floor(lons_2d / step_deg).astype(np.int32)
                iys = np.floor(lats_2d / step_deg).astype(np.int32)
                in_hull = np.zeros(TILE_SIZE * TILE_SIZE, dtype=bool)
                # Only test cells that aren't already near_any
                need_check = valid_mask & (~near_any)
                if np.any(need_check):
                    chk_idx = np.flatnonzero(need_check)
                    for ci in chk_idx:
                        if (int(ixs[ci]), int(iys[ci])) in filled_set:
                            in_hull[ci] = True
                valid_mask &= (near_any | in_hull)
            else:
                valid_mask &= near_any

        if not np.any(valid_mask):
            return None

        # 4. Quantize valid pixels to 0..14 and invalid pixels to NO_DATA_BUCKET (15)
        packed_planes = bytearray()
        inv_mask = ~valid_mask
        for t in range(5):
            buckets = np.searchsorted(thresh_arr, dists[t], side="right").astype(np.uint8)
            # Clamp finite distances into 0..14 (bucket 15 is reserved for NO DATA)
            np.minimum(buckets, 14, out=buckets)
            buckets[inv_mask] = NO_DATA_BUCKET
            paired = (buckets[0::2] << 4) | buckets[1::2]
            packed_planes.extend(paired.tobytes())
    else:
        # Pure-Python fallback
        lons_deg = [((tx + (px + 0.5) / TILE_SIZE) / n) * 360.0 - 180.0 for px in range(TILE_SIZE)]
        lats_deg = [math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + (py + 0.5) / TILE_SIZE) / n)))) for py in range(TILE_SIZE)]
        lons_rad = [math.radians(x) for x in lons_deg]
        lats_rad = [math.radians(y) for y in lats_deg]
        cos_lons = [math.cos(x) for x in lons_rad]
        sin_lons = [math.sin(x) for x in lons_rad]

        tier_buckets = [bytearray(TILE_SIZE * TILE_SIZE) for _ in range(5)]
        any_valid = False
        idx = 0

        for py in range(TILE_SIZE):
            lat_d = lats_deg[py]
            clat = math.cos(lats_rad[py])
            slat = math.sin(lats_rad[py])
            qz = EARTH_RADIUS_KM * slat
            rcl = EARTH_RADIUS_KM * clat
            for px in range(TILE_SIZE):
                lon_d = lons_deg[px]
                ok = True
                if poly_data is not None:
                    outers, holes = poly_data
                    ok = any(_ring_contains_point_py(r, lon_d, lat_d) for r in outers) and not any(
                        _ring_contains_point_py(h, lon_d, lat_d) for h in holes
                    )
                if not ok:
                    for t in range(5):
                        tier_buckets[t][idx] = NO_DATA_BUCKET
                    idx += 1
                    continue

                qx = rcl * cos_lons[px]
                qy = rcl * sin_lons[px]
                rmin = math.inf
                dvals = [14] * 5
                d0_val = math.inf
                for t in range(4, -1, -1):
                    if trees[t] is not None:
                        d = _query_pure_kdtree_radius(trees[t], qx, qy, qz, max_rad[t])
                        if d < rmin:
                            rmin = d
                    if t == 0:
                        d0_val = rmin
                    b = bisect.bisect_right(THRESHOLDS_KM, rmin) if math.isfinite(rmin) else 14
                    dvals[t] = min(14, b)

                if mask_km > 0.0 and d0_val > mask_km:
                    in_hull = False
                    if hull is not None:
                        step_deg = hull[4]
                        filled_set = hull[5]
                        in_hull = (math.floor(lon_d / step_deg), math.floor(lat_d / step_deg)) in filled_set
                    if not in_hull:
                        ok = False

                if ok:
                    any_valid = True
                    for t in range(5):
                        tier_buckets[t][idx] = dvals[t]
                else:
                    for t in range(5):
                        tier_buckets[t][idx] = NO_DATA_BUCKET
                idx += 1

        if not any_valid:
            return None

        packed_planes = bytearray()
        for t in range(5):
            tb = tier_buckets[t]
            for k in range(0, TILE_SIZE * TILE_SIZE, 2):
                packed_planes.append((tb[k] << 4) | tb[k + 1])

    compressed = zlib.compress(bytes(packed_planes), level=9)
    tile_dir = Path(out_dir_str) / str(z) / str(tx)
    tile_dir.mkdir(parents=True, exist_ok=True)
    tile_path = tile_dir / f"{ty}.bin"
    tile_path.write_bytes(compressed)
    return tx, ty, len(compressed)


# ==============================================================================
#  MAIN ENTRYPOINT
# ==============================================================================

def parse_bbox(val: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not val:
        return None
    parts = [float(x.strip()) for x in val.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must be S,W,N,E")
    s, w, n, e = parts
    if s >= n or w >= e:
        raise ValueError("--bbox invalid: require S < N and W < E")
    return (s, w, n, e)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build precomputed 4-bit remoteness tiles from .osm.pbf or .places.gz files."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Input .osm.pbf or .places.gz file(s)")
    parser.add_argument("-o", "--out", type=Path, default=Path("tiles"), help="Output directory (default: tiles)")
    parser.add_argument("-z", "--zoom", type=int, default=8, help="Web Mercator zoom (default: 8 ≈ 0.4-0.5 km/cell)")
    parser.add_argument("--poly", type=Path, default=None, help="Geofabrik .poly boundary file (outside = transparent)")
    parser.add_argument("--mask-km", type=float, default=35.0, help="Trim missing neighbors/ocean > N km from settlements (default: 35, 0 to disable)")
    parser.add_argument("--pad-tiles", type=int, default=0, help="Extra border tiles around settlements (default: 0)")
    parser.add_argument("--density", type=float, default=8000.0, help="Effective urban density (people/km2) for city radius (default: 8000)")
    parser.add_argument("--keep-untagged-cities", action="store_true", help="Keep place=city without population tag as Cities instead of demoting to Towns")
    parser.add_argument("--save-places", type=Path, default=None, help="Save extracted places to .places.gz for fast future re-runs")
    parser.add_argument("--bbox", type=str, default=None, help="Optional crop S,W,N,E in degrees")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)), help="Parallel worker count")
    parser.add_argument("--merge", action="store_true", help="Merge with existing manifest.json in output directory")
    args = parser.parse_args()

    for p in args.inputs:
        if not p.is_file():
            sys.exit(f"Error: Input file not found: {p}")

    poly_data = None
    if args.poly is not None:
        if not args.poly.is_file():
            sys.exit(f"Error: .poly file not found: {args.poly}")
        poly_data = parse_poly_file(args.poly)
        print(f"Loaded boundary {args.poly.name}: {len(poly_data[0])} outer ring(s), {len(poly_data[1])} hole(s)")

    bbox = parse_bbox(args.bbox)
    engine = "numpy + scipy.cKDTree (fast)" if HAS_SCIPY else "pure-Python KD-tree (install numpy scipy for ~50x speedup)"
    print(f"Engine: {engine} | Workers: {args.workers} | Zoom: {args.zoom}")

    t_start = time.perf_counter()
    raw_places = extract_raw_places(args.inputs, bbox, args.workers)
    if not raw_places:
        sys.exit("Error: No matching place nodes found in input file(s).")

    if args.save_places is not None:
        out_p = args.save_places
        if not out_p.name.endswith(".gz"):
            out_p = out_p.with_suffix(out_p.suffix + ".gz")
        print(f"Saving extracted places cache to {out_p}...")
        with gzip.open(out_p, "wt", encoding="utf-8") as gz:
            json.dump(raw_places, gz, separators=(",", ":"))

    # Classify places using population when available and assign urban radii
    tiers_latlon: List[List[Tuple[float, float]]] = [[] for _ in range(5)]
    tiers_radii_list: List[List[float]] = [[] for _ in range(5)]
    all_pts: List[Tuple[float, float]] = []
    demoted_cities = 0

    for lat, lon, raw_tier, pop in raw_places:
        final_tier, demoted = classify_settlement(raw_tier, pop, args.keep_untagged_cities)
        if demoted:
            demoted_cities += 1
        rad = urban_radius_km(pop, args.density)
        tiers_latlon[final_tier].append((lat, lon))
        tiers_radii_list[final_tier].append(rad)
        all_pts.append((lat, lon))

    print("Classified settlements by level:")
    names = ["Farms / isolated dwellings", "Hamlets", "Villages", "Towns", "Cities (100k+)"]
    for i, nm in enumerate(names):
        print(f"  {nm:28s}: {len(tiers_latlon[i]):,}")
    if demoted_cities:
        print(f"  (Reclassified {demoted_cities:,} place=city nodes with <100k or missing population to Towns)")

    active_tiles = determine_active_tiles(tiers_latlon, args.zoom, args.pad_tiles, poly_data)
    print(f"Candidate tiles at zoom {args.zoom}: {len(active_tiles):,}")

    hull_mask = build_filled_hull_mask(all_pts) if args.mask_km > 0 else None

    if HAS_SCIPY:
        tiers_ecef = []
        tiers_radii = []
        for t in range(5):
            pts = tiers_latlon[t]
            if not pts:
                tiers_ecef.append(np.empty((0, 3), dtype=np.float64))
                tiers_radii.append(np.empty(0, dtype=np.float64))
            else:
                arr = np.radians(np.array(pts, dtype=np.float64))
                clat = np.cos(arr[:, 0])
                ecef = np.column_stack((
                    EARTH_RADIUS_KM * clat * np.cos(arr[:, 1]),
                    EARTH_RADIUS_KM * clat * np.sin(arr[:, 1]),
                    EARTH_RADIUS_KM * np.sin(arr[:, 0]),
                ))
                tiers_ecef.append(ecef)
                tiers_radii.append(np.array(tiers_radii_list[t], dtype=np.float64))
    else:
        tiers_ecef = [
            [latlon_to_ecef_tuple(lat, lon) for lat, lon in pts]
            for pts in tiers_latlon
        ]
        tiers_radii = tiers_radii_list

    args.out.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    done_tiles = 0
    written_tiles: List[Tuple[int, int]] = []
    tasks = [(tx, ty, str(args.out)) for tx, ty in active_tiles]

    t_comp = time.perf_counter()
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(tiers_ecef, tiers_radii, args.zoom, poly_data, hull_mask, args.mask_km),
        ) as pool:
            for res in pool.map(_compute_and_write_tile, tasks, chunksize=4):
                done_tiles += 1
                if res is not None:
                    tx, ty, nbytes = res
                    total_bytes += nbytes
                    written_tiles.append((tx, ty))
                if done_tiles % 10 == 0 or done_tiles == len(tasks):
                    print(
                        f"\r  Processed {done_tiles}/{len(tasks)} tiles | "
                        f"written: {len(written_tiles):,} ({total_bytes / (1024*1024):.2f} MB)...",
                        end="", flush=True,
                    )
    else:
        _init_worker(tiers_ecef, tiers_radii, args.zoom, poly_data, hull_mask, args.mask_km)
        for task in tasks:
            done_tiles += 1
            res = _compute_and_write_tile(task)
            if res is not None:
                tx, ty, nbytes = res
                total_bytes += nbytes
                written_tiles.append((tx, ty))
            if done_tiles % 10 == 0 or done_tiles == len(tasks):
                print(
                    f"\r  Processed {done_tiles}/{len(tasks)} tiles | "
                    f"written: {len(written_tiles):,} ({total_bytes / (1024*1024):.2f} MB)...",
                    end="", flush=True,
                )

    print(
        f"\nTile generation complete in {time.perf_counter()-t_comp:.1f}s "
        f"({len(written_tiles):,} tiles written, {total_bytes / (1024*1024):.2f} MB)"
    )

    # Build/merge manifest.json
    tile_map: Dict[str, List[int]] = defaultdict(list)
    manifest_path = args.out / "manifest.json"
    if args.merge and manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("zoom") == args.zoom:
            for k, ys in old.get("tiles", {}).items():
                tile_map[k].extend(ys)

    for tx, ty in written_tiles:
        tile_map[str(tx)].append(ty)

    clean_map: Dict[str, List[int]] = {
        k: sorted(set(v)) for k, v in sorted(tile_map.items(), key=lambda kv: int(kv[0]))
    }

    all_s, all_w, all_n, all_e = 90.0, 180.0, -90.0, -180.0
    for sx, ys in clean_map.items():
        tx = int(sx)
        for ty in ys:
            s, w, n_lat, e = tile_bounds(tx, ty, args.zoom)
            all_s = min(all_s, s)
            all_w = min(all_w, w)
            all_n = max(all_n, n_lat)
            all_e = max(all_e, e)

    manifest = {
        "version": 2,
        "zoom": args.zoom,
        "tileSize": TILE_SIZE,
        "bitsPerCell": 4,
        "noDataBucket": NO_DATA_BUCKET,
        "thresholdsKm": THRESHOLDS_KM,
        "tiers": TIER_LABELS,
        "bounds": [round(all_s, 4), round(all_w, 4), round(all_n, 4), round(all_e, 4)],
        "tileCount": sum(len(v) for v in clean_map.values()),
        "tiles": clean_map,
    }
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {manifest_path} ({manifest['tileCount']} tiles indexed). Total elapsed: {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
