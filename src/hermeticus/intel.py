# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Intel GPUs (i915 and xe drivers). Unlike amdgpu, they have no sysfs files for memory use:
  * the size of a discrete card's memory comes from a driver query on its render node (once, cached);
  * memory in use comes from /proc/<pid>/fdinfo, so it covers your own processes (the model server
    included), not other users';
  * power comes from the energy counter of discrete cards. Integrated GPUs only have RAPL, which is
    readable by root alone, so they report none.
Nothing here wakes a runtime-suspended card."""
from __future__ import annotations

import ctypes
import os
import re
import struct
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PCI_IDS = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids")
XE_QUERY, XE_MEM_REGIONS = 0xC0286440, 1             # DRM_IOCTL_XE_DEVICE_QUERY, DRM_XE_DEVICE_QUERY_MEM_REGIONS
I915_QUERY, I915_MEM_REGIONS = 0xC0106479, 4         # DRM_IOCTL_I915_QUERY, DRM_I915_QUERY_MEMORY_REGIONS
REGION = 88                                          # size of one memory region in both drivers' replies
UNITS = {"": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
MAX_GAP = 10.0                                       # s: older energy readings would average in idle time


@dataclass(frozen=True)
class Card:
    dev: Path                        # /sys/class/drm/cardN/device
    driver: str                      # i915 | xe
    pdev: str                        # PCI address, as in fdinfo's drm-pdev
    asleep: bool


def cards(drm: str = "/sys/class/drm") -> list[Card]:
    out = []
    for card in sorted(Path(drm).glob("card[0-9]*")):
        dev = card / "device"
        try:
            if "-" in card.name or (dev / "vendor").read_text().strip() != "0x8086":
                continue
            driver = (dev / "driver").resolve().name
        except OSError:
            continue
        if driver not in ("i915", "xe"):
            continue
        try:
            asleep = (dev / "power" / "runtime_status").read_text().strip() == "suspended"
        except OSError:
            asleep = False
        out.append(Card(dev, driver, dev.resolve().name, asleep))
    return out


# ---------------------------------------------------------------- names
@lru_cache(maxsize=8)
def name_of(device_id: str) -> str:
    """Marketing name of a PCI device id ('0x56a0' -> 'Arc A770'), '' if unknown."""
    want = device_id.lower().removeprefix("0x")
    for f in PCI_IDS:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                inside = False
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    if not line.startswith("\t"):
                        if inside:
                            break
                        inside = line.startswith("8086")
                    elif inside and not line.startswith("\t\t") and line[1:].startswith(want):
                        m = re.search(r"\[([^\]]+)\]", line)
                        return (m.group(1) if m else "").replace("Intel ", "").replace(" Graphics", "")
        except OSError:
            continue
    return ""


def label(card: Card, discrete: bool) -> str:
    try:
        name = name_of((card.dev / "device").read_text().strip())
    except OSError:
        name = ""
    return name or ("Intel Arc" if discrete else "Intel iGPU")


# ---------------------------------------------------------------- memory
def xe_vram(ioctl, fd: int) -> int:
    """Bytes of device memory according to the xe driver (0 = integrated)."""
    q = bytearray(struct.pack("=QIIQ16x", 0, XE_MEM_REGIONS, 0, 0))
    ioctl(fd, XE_QUERY, q)                                   # size 0: the driver fills in how much it needs
    size = struct.unpack_from("=I", q, 12)[0]
    buf = ctypes.create_string_buffer(size)
    q = bytearray(struct.pack("=QIIQ16x", 0, XE_MEM_REGIONS, size, ctypes.addressof(buf)))
    ioctl(fd, XE_QUERY, q)
    count = struct.unpack_from("=I", buf, 0)[0]
    return sum(struct.unpack_from("=Q", buf, 8 + i * REGION + 8)[0] for i in range(count)
               if struct.unpack_from("=H", buf, 8 + i * REGION)[0] == 1)


def i915_vram(ioctl, fd: int) -> int:
    """Bytes of device memory according to the i915 driver (0 = integrated)."""
    def query(length: int, data: int) -> int:
        item = ctypes.create_string_buffer(struct.pack("=QiIQ", I915_MEM_REGIONS, length, 0, data), 24)
        ioctl(fd, I915_QUERY, bytearray(struct.pack("=IIQ", 1, 0, ctypes.addressof(item))))
        got = struct.unpack_from("=i", item, 8)[0]
        if got <= 0:                                         # negative errno, e.g. an old kernel
            raise OSError(-got, "i915 memory query failed")
        return got
    size = query(0, 0)
    buf = ctypes.create_string_buffer(size)
    query(size, ctypes.addressof(buf))
    count = struct.unpack_from("=I", buf, 0)[0]
    return sum(struct.unpack_from("=Q", buf, 16 + i * REGION + 8)[0] for i in range(count)
               if struct.unpack_from("=H", buf, 16 + i * REGION)[0] == 1)


_vram: dict[str, int] = {}                               # pdev -> bytes of device memory


def vram(card: Card) -> int | None:
    """Device memory in bytes, 0 for an integrated GPU, None when the driver cannot be asked."""
    if card.pdev in _vram:
        return _vram[card.pdev]
    import fcntl
    node = next(iter(sorted((card.dev / "drm").glob("renderD*"))), None)
    if node is None:
        return None
    try:
        fd = os.open(f"/dev/dri/{node.name}", os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        size = (xe_vram if card.driver == "xe" else i915_vram)(fcntl.ioctl, fd)
    except (OSError, struct.error):
        return None
    finally:
        os.close(fd)
    _vram[card.pdev] = size
    return size


def parse_fdinfo(text: str) -> tuple[str, str, dict[str, int]]:
    """(PCI address, client id, bytes per memory region) of one DRM file. Resident memory where the
    kernel reports it, else the total of allocated buffers."""
    pdev = client = ""
    sizes: dict[str, dict[str, int]] = {"resident": {}, "total": {}, "memory": {}}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        value = value.strip()
        if key == "drm-pdev":
            pdev = value
        elif key == "drm-client-id":
            client = value
        elif m := re.fullmatch(r"drm-(resident|total|memory)-(\w[\w-]*)", key):
            n, _, unit = value.partition(" ")
            if n.isdigit() and unit in UNITS:
                sizes[m.group(1)][m.group(2)] = int(n) * UNITS[unit]
    return pdev, client, sizes["resident"] or sizes["total"] or sizes["memory"]


def used(proc: str = "/proc") -> dict[str, dict[str, int]]:
    """PCI address -> bytes per memory region, summed over the DRM clients of our own processes."""
    out: dict[str, dict[str, int]] = {}
    seen: set[tuple[str, str]] = set()
    uid = os.getuid()
    try:
        entries = list(os.scandir(proc))
    except OSError:
        return out
    for d in entries:
        try:
            if not d.name.isdigit() or d.stat().st_uid != uid:
                continue
            fds = os.listdir(f"{d.path}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if not os.readlink(f"{d.path}/fd/{fd}").startswith("/dev/dri/"):
                    continue
                with open(f"{d.path}/fdinfo/{fd}", encoding="utf-8", errors="replace") as fh:
                    pdev, client, sizes = parse_fdinfo(fh.read())
            except OSError:
                continue
            if not pdev or (pdev, client) in seen:           # one client can hold many descriptors
                continue
            seen.add((pdev, client))
            card = out.setdefault(pdev, {})
            for region, n in sizes.items():
                card[region] = card.get(region, 0) + n
    return out


def ram_total(meminfo: str = "/proc/meminfo") -> int:
    try:
        m = re.search(r"^MemTotal:\s+(\d+) kB", Path(meminfo).read_text(), re.M)
    except OSError:
        return 0
    return int(m.group(1)) << 10 if m else 0


def memory(drm: str = "/sys/class/drm", proc: str = "/proc") -> list[tuple[str, int, int, bool]]:
    """(name, used, total, shared with the system) per Intel GPU; total 0 = asleep."""
    found = cards(drm)
    if not found:
        return []
    by_card = used(proc)
    out = []
    for c in found:
        if c.asleep:
            out.append((f"{label(c, c.pdev in _vram and _vram[c.pdev] > 0)} (asleep)", 0, 0, False))
            continue
        size = vram(c)
        if size is None:
            continue
        regions = by_card.get(c.pdev, {})
        if size:
            n = sum(v for r, v in regions.items() if r.startswith(("vram", "local")))
            out.append((label(c, True), min(n, size), size, False))
        elif total := ram_total():
            out.append((label(c, False), min(sum(regions.values()), total), total, True))
    return out


# ---------------------------------------------------------------- power
_energy: dict[str, tuple[float, int]] = {}               # counter file -> (time, microjoules)


def power(drm: str = "/sys/class/drm", now: float | None = None) -> list[tuple[str, float]]:
    """Watts per awake discrete card, averaged since the previous call (so the first one returns none)."""
    now = time.monotonic() if now is None else now
    out = []
    for c in cards(drm):
        if c.asleep:
            continue
        counter = _energy_file(c)
        if counter is None:
            continue
        try:
            uj = int(counter.read_text())
        except (OSError, ValueError):
            continue
        before = _energy.get(str(counter))
        _energy[str(counter)] = (now, uj)
        if before and 0 < now - before[0] <= MAX_GAP and uj >= before[1]:
            out.append((label(c, True), (uj - before[1]) / 1e6 / (now - before[0])))
    return out


def _energy_file(c: Card) -> Path | None:
    """The whole-card energy counter (xe labels it 'card'; i915 has a single one)."""
    for hw in sorted(c.dev.glob("hwmon/hwmon*")):
        try:
            if (hw / "name").read_text().strip() not in ("i915", "xe"):     # not the per-tile i915_gt0
                continue
        except OSError:
            continue
        files = sorted(hw.glob("energy*_input"))
        for want in ("card", "pkg"):
            for f in files:
                try:
                    if (hw / f.name.replace("_input", "_label")).read_text().strip() == want:
                        return f
                except OSError:
                    continue
        if files:
            return files[0]
    return None
