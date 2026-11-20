"""Video capture device discovery and interactive selection (Windows MSMF + fallback).

Uses Windows Media Foundation (MFEnumDeviceSources via ctypes) to list devices
in the exact index order used by OpenCV's CAP_MSMF backend, with zero extra
dependencies. Supports:
  - Interactive prompt on startup (when --source is omitted or 'select')
  - Exact numeric index (e.g. --source 0)
  - Friendly name substring matching (e.g. --source UVC02)
  - Video / image file paths
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Union

import cv2


@dataclass(frozen=True)
class CaptureDevice:
    index: int
    name: str


def _list_windows_msmf_devices() -> List[CaptureDevice]:
    """Enumerate video capture devices via Windows Media Foundation in CAP_MSMF index order."""
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def _guid(d1: int, d2: int, d3: int, d4: List[int]) -> GUID:
        return GUID(d1, d2, d3, (ctypes.c_ubyte * 8)(*d4))

    mf_source_type = _guid(0xC60AC5FE, 0x252A, 0x478F, [0xA0, 0xEF, 0xBC, 0x8F, 0xA5, 0xF7, 0xCA, 0xD3])
    mf_vidcap_guid = _guid(0x8AC3587A, 0x4AE7, 0x42D8, [0x99, 0xE0, 0x0A, 0x60, 0x13, 0xEE, 0xF9, 0x0F])
    mf_friendly_name = _guid(0x60D0E559, 0x52F8, 0x4FA2, [0xBB, 0xCE, 0xAC, 0xDB, 0x34, 0xA8, 0xEC, 0x01])

    ole32 = ctypes.windll.ole32
    mfplat = ctypes.windll.mfplat
    mf = ctypes.windll.mf

    # COINIT_MULTITHREADED = 0x0 (ignore RPC_E_CHANGED_MODE if already initialized)
    ole32.CoInitializeEx(None, 0)
    hr = mfplat.MFStartup(0x00020070, 0)
    if hr != 0:
        raise OSError(f"MFStartup failed: 0x{hr & 0xFFFFFFFF:08X}")

    attrs = ctypes.c_void_p()
    devices = ctypes.POINTER(ctypes.c_void_p)()
    count = wintypes.UINT(0)
    results: List[CaptureDevice] = []

    try:
        hr = mfplat.MFCreateAttributes(ctypes.byref(attrs), 1)
        if hr != 0:
            raise OSError(f"MFCreateAttributes failed: 0x{hr & 0xFFFFFFFF:08X}")

        vtable = ctypes.cast(
            ctypes.cast(attrs, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        # IMFAttributes::SetGUID -> vtable index 24
        set_guid = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(GUID)
        )(vtable[24])
        hr = set_guid(attrs, ctypes.byref(mf_source_type), ctypes.byref(mf_vidcap_guid))
        if hr != 0:
            raise OSError(f"SetGUID failed: 0x{hr & 0xFFFFFFFF:08X}")

        hr = mf.MFEnumDeviceSources(attrs, ctypes.byref(devices), ctypes.byref(count))
        if hr != 0:
            raise OSError(f"MFEnumDeviceSources failed: 0x{hr & 0xFFFFFFFF:08X}")

        for idx in range(count.value):
            dev = devices[idx]
            dv = ctypes.cast(
                ctypes.cast(dev, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            # IMFAttributes::GetAllocatedString -> vtable index 13
            get_alloc_str = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(GUID),
                ctypes.POINTER(ctypes.c_wchar_p),
                ctypes.POINTER(wintypes.UINT),
            )(dv[13])
            name_ptr = ctypes.c_wchar_p()
            name_len = wintypes.UINT(0)
            hr2 = get_alloc_str(
                dev, ctypes.byref(mf_friendly_name), ctypes.byref(name_ptr), ctypes.byref(name_len)
            )
            if hr2 == 0 and name_ptr.value:
                name = str(name_ptr.value)
                ole32.CoTaskMemFree(name_ptr)
            else:
                name = f"Camera #{idx}"
            results.append(CaptureDevice(index=idx, name=name))
            # IUnknown::Release -> vtable index 2
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(dv[2])(dev)
    finally:
        if devices:
            ole32.CoTaskMemFree(devices)
        if attrs:
            vtable = ctypes.cast(
                ctypes.cast(attrs, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(attrs)
        mfplat.MFShutdown()

    return results


def _probe_opencv_devices(max_probe: int = 8) -> List[CaptureDevice]:
    """Cross-platform fallback: probe camera indices 0..max_probe-1 via OpenCV."""
    results: List[CaptureDevice] = []
    prev_level = None
    try:
        prev_level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass

    try:
        for idx in range(max_probe):
            if sys.platform == "win32":
                cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
            else:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                name = f"Video Device #{idx}"
                if sys.platform.startswith("linux"):
                    sysfs_name = Path(f"/sys/class/video4linux/video{idx}/name")
                    if sysfs_name.exists():
                        name = sysfs_name.read_text(encoding="utf-8", errors="ignore").strip() or name
                results.append(CaptureDevice(index=idx, name=name))
                cap.release()
    finally:
        if prev_level is not None:
            try:
                cv2.utils.logging.setLogLevel(prev_level)
            except Exception:
                pass

    return results


def list_capture_devices(max_probe: int = 8) -> List[CaptureDevice]:
    """List available video capture devices with their OpenCV indices and friendly names."""
    if sys.platform == "win32":
        try:
            return _list_windows_msmf_devices()
        except Exception:
            pass
    return _probe_opencv_devices(max_probe=max_probe)


def resolve_capture_source(
    source_arg: str = "",
    devices: Optional[List[CaptureDevice]] = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> Union[int, str]:
    """Resolve --source into a file path or camera index, prompting interactively if omitted.

    Supported source_arg values:
      - Existing file path (image or video) -> returns str path
      - Non-negative integer string ("0", "3") -> returns int index
      - "" or "select" -> lists detected devices and prompts user to choose
      - Name substring (e.g. "UVC02", "Display capture") -> matches device by friendly name
    """
    raw = (source_arg or "").strip()

    # 1. Existing image/video file path
    if raw and Path(raw).is_file():
        return raw

    # 2. Explicit numeric camera index
    if raw.isdigit():
        return int(raw)

    dev_list = devices if devices is not None else list_capture_devices()
    if not dev_list:
        raise RuntimeError("未检测到任何可用的视频采集设备，请检查采集卡连接或是否被 OBS 占用。")

    # 3. Substring match by device friendly name (e.g. --source UVC02)
    if raw and raw.lower() not in {"select", "auto"}:
        q = raw.lower()
        matches = [d for d in dev_list if q in d.name.lower()]
        if len(matches) == 1:
            d = matches[0]
            print_fn(f"已按名称匹配采集设备: [{d.index}] {d.name}")
            return d.index
        if len(matches) > 1:
            print_fn(f"名称 '{raw}' 匹配到多个设备，请从中选择：")
            dev_list = matches
        else:
            avail = ", ".join(f"[{d.index}] {d.name}" for d in dev_list)
            raise ValueError(f"未找到名称包含 '{raw}' 的采集设备。当前可用设备: {avail}")

    # 4. Interactive selection menu
    print_fn("\n检测到以下视频采集设备：")
    for d in dev_list:
        print_fn(f"  [{d.index}] {d.name}")

    default_idx = dev_list[0].index
    valid_indices = {d.index for d in dev_list}

    while True:
        choice = input_fn(f"请选择要使用的采集设备编号 (直接回车默认选择 [{default_idx}]): ").strip()
        if not choice:
            chosen = default_idx
        elif choice.isdigit() and int(choice) in valid_indices:
            chosen = int(choice)
        else:
            print_fn(f"无效输入 '{choice}'，请输入列表中的设备编号: {sorted(valid_indices)}")
            continue

        chosen_dev = next(d for d in dev_list if d.index == chosen)
        print_fn(f"已选择采集设备: [{chosen_dev.index}] {chosen_dev.name}\n")
        return chosen_dev.index
