"""Platform resource counters used by edge benchmark diagnostic workers."""

import subprocess
import sys
from pathlib import Path


LINUX = sys.platform.startswith("linux")
WINDOWS = sys.platform == "win32"
CPU_ROOT = Path("/sys/devices/system/cpu")

def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def proc_fields(path):
    fields = {}
    for line in read_text(path).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key] = value.strip()
    return fields


def kib(fields, name):
    return int(fields[name].split()[0]) if name in fields else None


def windows_memory(pid):
    import ctypes as c
    from ctypes import wintypes as w

    class ProcessMemory(c.Structure):
        _fields_ = [("size", w.DWORD), ("faults", w.DWORD)] + [
            (key, c.c_size_t) for key in ("peak_rss", "rss", "peak_pool_paged", "pool_paged",
                                         "peak_pool_nonpaged", "pool_nonpaged", "commit", "peak_commit")]

    class SystemMemory(c.Structure):
        _fields_ = [("size", w.DWORD), ("load", w.DWORD)] + [
            (key, c.c_ulonglong) for key in ("total", "available", "page_total", "page_available",
                                             "virtual_total", "virtual_available", "virtual_extended")]

    kernel = c.windll.kernel32
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(ProcessMemory), w.DWORD]
    process, system = ProcessMemory(), SystemMemory()
    process.size, system.size = c.sizeof(process), c.sizeof(system)
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    try:
        ok = handle and kernel.K32GetProcessMemoryInfo(handle, c.byref(process), process.size)
    finally:
        if handle:
            kernel.CloseHandle(handle)
    system_ok = kernel.GlobalMemoryStatusEx(c.byref(system))
    return dict(rss_kib=process.rss // 1024 if ok else None,
                peak_rss_kib=process.peak_rss // 1024 if ok else None,
                available_kib=system.available // 1024 if system_ok else None,
                total_kib=system.total // 1024 if system_ok else None,
                process_swap_kib=None, system_swap_used_kib=None, system_swap_total_kib=None)


def memory(pid):
    if WINDOWS:
        return windows_memory(pid)
    process = proc_fields(f"/proc/{pid}/status")
    system = proc_fields("/proc/meminfo")
    swap_total, swap_free = kib(system, "SwapTotal"), kib(system, "SwapFree")
    return dict(rss_kib=kib(process, "VmRSS"), peak_rss_kib=kib(process, "VmHWM"),
                available_kib=kib(system, "MemAvailable"), total_kib=kib(system, "MemTotal"),
                process_swap_kib=kib(process, "VmSwap"),
                system_swap_used_kib=None if swap_total is None else swap_total - swap_free,
                system_swap_total_kib=swap_total)


def cpu_temperature():
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        if read_text(zone / "type").lower() in {"cpu-thermal", "cpu_thermal", "soc_thermal"}:
            value = read_text(zone / "temp")
            if value.lstrip("-").isdigit():
                return int(value) / 1000
    return None


THROTTLE_BITS = {
    0: "undervoltage_now", 1: "frequency_capped_now", 2: "throttled_now", 3: "soft_temperature_limit_now",
    16: "undervoltage_occurred", 17: "frequency_capped_occurred", 18: "throttled_occurred",
    19: "soft_temperature_limit_occurred",
}


def vcgencmd(command):
    if not LINUX:
        return ""
    try:
        result = subprocess.run(["vcgencmd", command], capture_output=True, text=True, timeout=2, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def board_status():
    temperature = cpu_temperature()
    if temperature is None:
        value = vcgencmd("measure_temp")
        if value.startswith("temp=") and value.endswith("'C"):
            temperature = float(value[5:-2])
    value = vcgencmd("get_throttled")
    throttling = int(value.removeprefix("throttled="), 16) if value.startswith("throttled=0x") else None
    return dict(temperature_c=temperature,
                cpu_frequencies_khz=cpu_frequencies(),
                throttling=hex(throttling) if throttling is not None else None,
                throttle_flags=[name for bit, name in THROTTLE_BITS.items() if throttling & (1 << bit)]
                if throttling is not None else None)


def cpu_frequencies():
    return {path.parent.parent.name: int(value)
            for path in sorted(CPU_ROOT.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))
            if (value := read_text(path)).isdigit()}


def cpu_ticks():
    """Return system busy and total ticks without double-counting guest ticks."""
    for line in read_text("/proc/stat").splitlines():
        if line.startswith("cpu "):
            ticks = [int(value) for value in line.split()[1:9]]
            return sum(ticks) - sum(ticks[3:5]), sum(ticks)
    return None


def system_cpu_percent(previous, current):
    if previous is None or current is None or current[1] <= previous[1]:
        return None
    return 100 * (current[0] - previous[0]) / (current[1] - previous[1])


def swap_pages():
    return {fields[0]: int(fields[1]) for line in read_text("/proc/vmstat").splitlines()
            if (fields := line.split()) and fields[0] in {"pswpin", "pswpout"}}


def guard(snapshot, start_swap, temperature, spec):
    limits = (("rss_kib", spec["max_rss_mib"], 1), ("peak_rss_kib", spec["max_rss_mib"], 1),
              ("available_kib", spec["min_available_mib"], -1),
              ("process_swap_kib", spec["max_swap_growth_mib"], 1))
    for name, limit, direction in limits:
        value = snapshot[name]
        if limit and value is not None and direction * value > direction * limit * 1024:
            return f"{name} crossed {limit} MiB ({value / 1024:.1f} MiB)"
    swap = snapshot["system_swap_used_kib"]
    limit = spec["max_swap_growth_mib"]
    if limit and swap is not None and start_swap is not None and swap - start_swap > limit * 1024:
        return f"System swap grew by {(swap - start_swap) / 1024:.1f} MiB"
    if spec["max_temperature_c"] and temperature is not None and temperature > spec["max_temperature_c"]:
        return f"CPU temperature exceeded {spec['max_temperature_c']} C"
    return None


