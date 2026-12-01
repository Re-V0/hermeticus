# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Intel GPUs: fake sysfs, fake /proc and fake driver queries (struct layouts checked against the
kernel headers xe_drm.h / i915_drm.h)."""
import ctypes
import os
import struct
from functools import lru_cache
from pathlib import Path

import pytest

from hermeticus import intel, server as srv

GB = 1 << 30


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(intel, "name_of", lru_cache(intel.name_of.__wrapped__))
    monkeypatch.setattr(intel, "_vram", {})
    monkeypatch.setattr(intel, "_energy", {})
    monkeypatch.setattr(srv, "_intel_cache", (0.0, []))
    yield


def add_card(root: Path, n: int, driver: str, pdev: str, device: str, status: str = "active") -> Path:
    real = root / "pci" / pdev
    (real / "power").mkdir(parents=True)
    (real / "drm" / f"renderD{128 + n}").mkdir(parents=True)
    (root / "drivers" / driver).mkdir(parents=True, exist_ok=True)
    (real / "driver").symlink_to(root / "drivers" / driver)
    (real / "vendor").write_text("0x8086\n")
    (real / "device").write_text(device + "\n")
    (real / "power" / "runtime_status").write_text(status + "\n")
    (root / "drm" / f"card{n}").mkdir(parents=True)
    (root / "drm" / f"card{n}" / "device").symlink_to(real)
    return real


def fdinfo(driver: str, pdev: str, client: int, **regions: str) -> str:
    lines = ["pos:\t0", "flags:\t02100002", f"drm-driver:\t{driver}", f"drm-client-id:\t{client}", f"drm-pdev:\t{pdev}"]
    return "\n".join(lines + [f"drm-{k.replace('_', '-')}:\t{v}" for k, v in regions.items()]) + "\n"


def add_fd(proc: Path, pid: int, fd: int, text: str, target: str = "/dev/dri/renderD128") -> None:
    for d in ("fd", "fdinfo"):
        (proc / str(pid) / d).mkdir(parents=True, exist_ok=True)
    (proc / str(pid) / "fd" / str(fd)).symlink_to(target)
    (proc / str(pid) / "fdinfo" / str(fd)).write_text(text)


# ---------------------------------------------------------------- driver queries
def region(cls: int, size: int) -> bytes:
    return struct.pack("=HHIQQ", cls, 0, 0, size, 0) + bytes(64)


def test_xe_memory_query():
    reply = struct.pack("=II", 3, 0) + region(0, 32 * GB) + region(1, 12 * GB) + region(1, 4 * GB)

    def ioctl(fd, req, arg):
        assert req == 0xC0286440 and len(arg) == 40
        _, query, size, data = struct.unpack_from("=QIIQ", arg)
        assert query == 1
        if not data:
            struct.pack_into("=I", arg, 12, len(reply))
        else:
            ctypes.memmove(data, reply, size)
    assert intel.xe_vram(ioctl, 0) == 16 * GB


def i915_ioctl(reply: bytes):
    def ioctl(fd, req, arg):
        assert req == 0xC0106479 and len(arg) == 16
        n, _, items = struct.unpack("=IIQ", arg)
        qid, length, _, data = struct.unpack("=QiIQ", ctypes.string_at(items, 24))
        assert n == 1 and qid == 4
        if data:
            assert length == len(reply)
            ctypes.memmove(data, reply, length)
        ctypes.memmove(items + 8, struct.pack("=i", len(reply) or -22), 4)
    return ioctl


def test_i915_memory_query():
    reply = struct.pack("=I12x", 2) + region(0, 32 * GB) + region(1, 16 * GB)
    assert intel.i915_vram(i915_ioctl(reply), 0) == 16 * GB
    assert intel.i915_vram(i915_ioctl(struct.pack("=I12x", 1) + region(0, 32 * GB)), 0) == 0
    with pytest.raises(OSError):
        intel.i915_vram(i915_ioctl(b""), 0)                # an old kernel rejects the query


def test_unanswered_query_hides_the_card_instead_of_guessing(tmp_path):
    add_card(tmp_path, 0, "xe", "0000:03:00.0", "0xe20b")
    (tmp_path / "proc").mkdir()
    os.rename(tmp_path / "pci/0000:03:00.0/drm/renderD128", tmp_path / "pci/0000:03:00.0/drm/renderD999999")
    assert intel.memory(str(tmp_path / "drm"), str(tmp_path / "proc")) == []


# ---------------------------------------------------------------- memory in use
def test_discrete_and_integrated_memory(tmp_path, monkeypatch):
    add_card(tmp_path, 0, "i915", "0000:00:02.0", "0x46a6")
    add_card(tmp_path, 1, "xe", "0000:03:00.0", "0xe20b")
    add_card(tmp_path, 2, "i915", "0000:04:00.0", "0x56a0")
    (tmp_path / "drm" / "card0-eDP-1").mkdir()
    proc = tmp_path / "proc"
    xe = fdinfo("xe", "0000:03:00.0", 7, total_vram0="9 GiB", resident_vram0="8 GiB", resident_system="512 MiB")
    add_fd(proc, 100, 3, xe)
    add_fd(proc, 100, 4, xe)                                # the same client again: counted once
    add_fd(proc, 101, 3, fdinfo("i915", "0000:00:02.0", 7, total_system0="1048576 KiB"))
    add_fd(proc, 102, 9, fdinfo("i915", "0000:04:00.0", 2, total_local0="3 GiB", total_system0="1 GiB"))
    add_fd(proc, 103, 1, "not a drm file", "/tmp/x")
    (proc / "self").mkdir()
    monkeypatch.setattr(intel, "_vram", {"0000:00:02.0": 0, "0000:03:00.0": 12 * GB, "0000:04:00.0": 16 * GB})
    monkeypatch.setattr(intel, "ram_total", lambda: 32 * GB)
    monkeypatch.setattr(intel, "name_of", lambda d: {"0xe20b": "Arc B580"}.get(d, ""))
    assert intel.memory(str(tmp_path / "drm"), str(proc)) == [
        ("Intel iGPU", 1 * GB, 32 * GB, True), ("Arc B580", 8 * GB, 12 * GB, False), ("Intel Arc", 3 * GB, 16 * GB, False)]


def test_sleeping_card_is_not_opened(tmp_path, monkeypatch):
    add_card(tmp_path, 0, "xe", "0000:03:00.0", "0xffff", "suspended")
    (tmp_path / "proc").mkdir()
    monkeypatch.setattr(intel, "vram", lambda c: pytest.fail("opened a sleeping card"))
    g = intel.memory(str(tmp_path / "drm"), str(tmp_path / "proc"))
    assert g == [("Intel iGPU (asleep)", 0, 0, False)]
    assert intel.power(str(tmp_path / "drm")) == []


def test_other_vendors_and_drivers_are_ignored(tmp_path):
    real = add_card(tmp_path, 0, "vfio-pci", "0000:03:00.0", "0xe20b")
    assert intel.cards(str(tmp_path / "drm")) == []
    (real / "vendor").write_text("0x1002")
    assert intel.cards(str(tmp_path / "drm")) == [] and intel.cards(str(tmp_path / "none")) == []


def test_idle_polling_is_rare(monkeypatch):
    calls = []
    monkeypatch.setattr(intel, "memory", lambda: calls.append(1) or [("Arc A770", 1, 2, False)])
    for _ in range(5):
        assert srv.intel_gpus(busy=False)[0].name == "Arc A770"
    assert len(calls) == 1
    srv.intel_gpus(busy=True)
    assert len(calls) == 2


# ---------------------------------------------------------------- power and names
def test_power_from_the_card_energy_counter(tmp_path):
    real = add_card(tmp_path, 0, "xe", "0000:03:00.0", "0xffff")
    gt, hw = real / "hwmon" / "hwmon1", real / "hwmon" / "hwmon2"
    for d, name in ((gt, "i915_gt0"), (hw, "xe")):
        d.mkdir(parents=True)
        (d / "name").write_text(name + "\n")
        (d / "energy1_input").write_text("0")
    (hw / "energy1_label").write_text("pkg\n")
    (hw / "energy2_label").write_text("card\n")
    (hw / "energy2_input").write_text("1000000")
    drm = str(tmp_path / "drm")
    assert intel.power(drm, now=100.0) == []                 # nothing to compare with yet
    (hw / "energy2_input").write_text("301000000")
    assert intel.power(drm, now=102.0) == [("Intel Arc", 150.0)]
    (hw / "energy2_input").write_text("901000000")
    assert intel.power(drm, now=200.0) == []                 # a long idle gap is not averaged in
    (hw / "energy2_input").write_text("5")
    assert intel.power(drm, now=201.0) == []                 # counter reset


def test_names_come_from_the_intel_block_of_pci_ids(tmp_path, monkeypatch):
    f = tmp_path / "pci.ids"
    f.write_text("# x\n1425  Chelsio\n\t56a0  Wire Controller [NOT ME]\n8086  Intel\n\t46a6  Alder Lake-P GT2 [Iris Xe Graphics]\n"
                 "\t\t1043 56a0  Sub [NOT ME]\n\t56a0  DG2 [Arc A770]\n\t7d55  Meteor Lake-P [Intel Arc Graphics]\n9999  Z\n\te20b  Z [NOT ME]\n")
    monkeypatch.setattr(intel, "PCI_IDS", (str(f),))
    assert [intel.name_of(d) for d in ("0x56a0", "0x46A6", "0x7d55", "0xe20b")] == ["Arc A770", "Iris Xe", "Arc", ""]
