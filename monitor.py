"""Continuous hardware monitor that survives crashes.

Run this in a SEPARATE terminal before / alongside training:

    python monitor.py

It writes one CSV row per sample (default 1 sec) and flushes to disk every
row, so if the PC hard-shuts off the log up to the last second is preserved.

After a crash:
    python monitor.py --analyze logs/monitor_<timestamp>.csv
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

# Defaults: AMD Ryzens throttle ~95°C; RTX 50-series GPUs throttle ~88°C
CPU_WARN, CPU_CRIT = 85.0, 95.0
GPU_WARN, GPU_CRIT = 80.0, 87.0

NVIDIA_FIELDS = [
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "fan.speed",
    "clocks.current.sm",
]

CSV_HEADER = [
    "timestamp", "uptime_s",
    "gpu_temp_c", "gpu_power_w", "gpu_power_lim_w",
    "gpu_mem_used_mib", "gpu_mem_total_mib", "gpu_util_pct",
    "gpu_fan_pct", "gpu_clock_mhz",
    "cpu_temp_c", "cpu_util_pct", "cpu_freq_mhz",
    "ram_used_gb", "ram_total_gb",
    "load_1m", "load_5m",
    "amdgpu_temp_c", "nvme_temp_c",
]


# ----------- pollers -----------

def nvidia_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(NVIDIA_FIELDS)}",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=2,
        ).decode().strip().split("\n")[0].split(",")
        out = [v.strip() for v in out]
        def _f(s):
            try: return float(s)
            except: return None
        return dict(
            gpu_temp_c       = _f(out[0]),
            gpu_power_w      = _f(out[1]),
            gpu_power_lim_w  = _f(out[2]),
            gpu_mem_used_mib = _f(out[3]),
            gpu_mem_total_mib= _f(out[4]),
            gpu_util_pct     = _f(out[5]),
            gpu_fan_pct      = _f(out[6]),
            gpu_clock_mhz    = _f(out[7]),
        )
    except Exception:
        return {k: None for k in (
            "gpu_temp_c","gpu_power_w","gpu_power_lim_w","gpu_mem_used_mib",
            "gpu_mem_total_mib","gpu_util_pct","gpu_fan_pct","gpu_clock_mhz")}


def sensors_sample():
    try:
        data = json.loads(subprocess.check_output(
            ["sensors", "-j"], stderr=subprocess.DEVNULL, timeout=2).decode())
    except Exception:
        return {"cpu_temp_c": None, "amdgpu_temp_c": None, "nvme_temp_c": None}

    cpu = amd = nvme = None
    for chip, body in data.items():
        if chip.startswith("k10temp"):
            for k, v in body.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if "input" in kk and isinstance(vv, (int, float)):
                            cpu = max(cpu or 0, vv)
        elif chip.startswith("amdgpu"):
            for k, v in body.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if "input" in kk and isinstance(vv, (int, float)):
                            amd = max(amd or 0, vv)
        elif chip.startswith("nvme"):
            for k, v in body.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if "input" in kk and isinstance(vv, (int, float)):
                            nvme = max(nvme or 0, vv)
    return {"cpu_temp_c": cpu, "amdgpu_temp_c": amd, "nvme_temp_c": nvme}


def system_sample():
    cpu_util = psutil.cpu_percent(interval=None)
    freq = psutil.cpu_freq()
    vm = psutil.virtual_memory()
    load1, load5, _ = psutil.getloadavg()
    return dict(
        cpu_util_pct = cpu_util,
        cpu_freq_mhz = (freq.current if freq else None),
        ram_used_gb  = round((vm.total - vm.available) / 1e9, 2),
        ram_total_gb = round(vm.total / 1e9, 2),
        load_1m      = round(load1, 2),
        load_5m      = round(load5, 2),
    )


def colored(s, code):
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() else s


def status_line(row):
    gpu_t = row.get("gpu_temp_c"); cpu_t = row.get("cpu_temp_c")
    def fmt(val, warn, crit, unit=""):
        if val is None: return f"--{unit}"
        s = f"{val:.0f}{unit}"
        if val >= crit: return colored(s, "1;31")    # bold red
        if val >= warn: return colored(s, "33")      # yellow
        return s

    return (
        f"GPU {fmt(gpu_t, GPU_WARN, GPU_CRIT, '°C'):>7} "
        f"{(row.get('gpu_power_w') or 0):.0f}W/"
        f"{(row.get('gpu_power_lim_w') or 0):.0f}W "
        f"{(row.get('gpu_util_pct') or 0):.0f}%util "
        f"fan {(row.get('gpu_fan_pct') or 0):.0f}%  |  "
        f"CPU {fmt(cpu_t, CPU_WARN, CPU_CRIT, '°C'):>7} "
        f"{(row.get('cpu_util_pct') or 0):.0f}%util  |  "
        f"RAM {(row.get('ram_used_gb') or 0):.1f}/{(row.get('ram_total_gb') or 0):.0f}G  |  "
        f"NVMe {(row.get('nvme_temp_c') or 0):.0f}°C"
    )


# ----------- main loop -----------

def run(args):
    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LOG_DIR / f"monitor_{stamp}.csv"
    print(f"writing to {out}")
    print(f"thresholds: CPU warn={CPU_WARN}°C crit={CPU_CRIT}°C, GPU warn={GPU_WARN}°C crit={GPU_CRIT}°C")
    print("press Ctrl+C to stop\n")

    start = time.time()
    psutil.cpu_percent(interval=None)  # prime

    with open(out, "w", newline="", buffering=1) as f:  # line-buffered
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        w.writeheader()
        f.flush()

        try:
            while True:
                t0 = time.time()
                row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                       "uptime_s": int(t0 - start)}
                row.update(nvidia_sample())
                row.update(sensors_sample())
                row.update(system_sample())
                w.writerow({k: row.get(k) for k in CSV_HEADER})
                f.flush()
                import os as _os
                _os.fsync(f.fileno())   # force to disk every sample

                print(f"[{row['timestamp']}] {status_line(row)}")
                elapsed = time.time() - t0
                time.sleep(max(0.0, args.interval - elapsed))
        except KeyboardInterrupt:
            print("\nstopped.")
        print(f"log saved to {out}")


def analyze(path):
    import csv as _csv
    with open(path) as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        print("empty log."); return

    def col(name, cast=float):
        out = []
        for r in rows:
            v = r.get(name)
            if v in (None, "", "None"): continue
            try: out.append(cast(v))
            except: pass
        return out

    cpu = col("cpu_temp_c"); gpu = col("gpu_temp_c")
    pwr = col("gpu_power_w"); ramu = col("ram_used_gb")
    util_g = col("gpu_util_pct"); util_c = col("cpu_util_pct")

    print(f"\n=== {path} ===")
    print(f"  samples       : {len(rows)}")
    print(f"  duration      : {rows[0]['timestamp']}  →  {rows[-1]['timestamp']}")
    if cpu:
        print(f"  CPU temp      : max {max(cpu):>5.1f}°C  avg {sum(cpu)/len(cpu):>5.1f}°C  last {cpu[-1]:>5.1f}°C")
        if max(cpu) >= CPU_CRIT:
            print(colored(f"    !! CPU exceeded {CPU_CRIT}°C — almost certainly the cause of shutdown", "1;31"))
        elif max(cpu) >= CPU_WARN:
            print(colored(f"    ! CPU exceeded warn threshold {CPU_WARN}°C", "33"))
    if gpu:
        print(f"  GPU temp      : max {max(gpu):>5.1f}°C  avg {sum(gpu)/len(gpu):>5.1f}°C  last {gpu[-1]:>5.1f}°C")
        if max(gpu) >= GPU_CRIT:
            print(colored(f"    !! GPU exceeded {GPU_CRIT}°C", "1;31"))
    if pwr:
        print(f"  GPU power     : max {max(pwr):>5.0f}W  avg {sum(pwr)/len(pwr):>5.0f}W")
    if util_g:
        print(f"  GPU util      : max {max(util_g):>5.0f}%  avg {sum(util_g)/len(util_g):>5.0f}%")
    if util_c:
        print(f"  CPU util      : max {max(util_c):>5.0f}%  avg {sum(util_c)/len(util_c):>5.0f}%")
    if ramu:
        print(f"  RAM used      : max {max(ramu):>5.1f}G  last {ramu[-1]:>5.1f}G")

    last = rows[-1]
    print(f"\n  LAST sample (= last reading before crash if PC died):")
    print(f"    {last['timestamp']}  gpu={last.get('gpu_temp_c')}°C  cpu={last.get('cpu_temp_c')}°C  "
          f"power={last.get('gpu_power_w')}W")


def main():
    ap = argparse.ArgumentParser(description="Hardware monitor with crash-safe logging")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (default 1.0)")
    ap.add_argument("--analyze", default=None, help="post-mortem: analyze an existing CSV log")
    args = ap.parse_args()

    if args.analyze:
        analyze(args.analyze); return

    for tool in ("nvidia-smi", "sensors"):
        if shutil.which(tool) is None:
            print(f"warning: '{tool}' not on PATH; that column will be empty")
    run(args)


if __name__ == "__main__":
    main()
