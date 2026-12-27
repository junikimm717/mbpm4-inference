#!/usr/bin/env python3
"""
Lightweight macOS Apple Silicon (M4 Pro) GPU + memory + thermal + llama-server
telemetry collector and per-turn slowdown analyzer (zero sudo, pure stdlib).

Features:
  - GPU util & wired GPU memory via IOKit (`ioreg -r -d 1 -c IOAccelerator`)
  - Thermal state via `NSProcessInfo.processInfo.thermalState` (ctypes, zero fork)
  - Per-process `llama-server` RSS, physical footprint, major page-ins, and exact
    SSD bytes read via `proc_pid_rusage(RUSAGE_INFO_V4)` (ctypes, zero fork)
  - System memory pressure, swap usage, and `vm_stat` page-in rate
  - `llama-server /slots` active state
  - Adaptive polling: 5 Hz while generating (+2 s tail), 1 Hz idle
  - Rotating JSONL log (`tools/telemetry.jsonl`, 25 MiB) + atomic latest snapshot
    (`tools/telemetry-latest.json`) for `chat-agent` and `pi`
  - `--analyze [N]`: correlates `chat-agent/turns.jsonl` (and sessions fallback)
    with hardware snapshots to isolate whether a slow turn was caused by
    speculation acceptance (`tok/step`), hardware step rate (`st/s`: thermal,
    GPU contention, SSD page-ins), or cold mmap eviction (`TTFT`).

Usage:
  ./tools/telemetry.py --once          # Single JSON snapshot
  ./tools/telemetry.py --daemon        # Background collector
  ./tools/telemetry.py --watch         # Live terminal HUD
  ./tools/telemetry.py --analyze [N]   # Diagnose last N chat turns (default 15)
"""

import argparse
import ctypes
import glob
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_LOG = HERE / "telemetry.jsonl"
DEFAULT_LATEST = HERE / "telemetry-latest.json"
DEFAULT_TURNS = ROOT / "chat-agent" / "turns.jsonl"
DEFAULT_SESSIONS = ROOT / "chat-agent" / "sessions"
DEFAULT_URL = os.environ.get("TELEMETRY_LLAMA_URL", "http://127.0.0.1:8080")
MAX_LOG_BYTES = 25 * 1024 * 1024

THERMAL_NAMES = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}
PRESSURE_NAMES = {1: "normal", 2: "warn", 4: "critical"}


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


class ThermalReader:
    def __init__(self) -> None:
        self._ok = False
        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.restype = ctypes.c_void_p
            msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            self._msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            cls = objc.objc_getClass(b"NSProcessInfo")
            self._pi = msg_ptr(cls, objc.sel_registerName(b"processInfo"))
            self._sel_ts = objc.sel_registerName(b"thermalState")
            self._ok = bool(self._pi and self._sel_ts)
        except Exception:
            self._ok = False

    def read(self) -> Tuple[Optional[int], str]:
        if not self._ok:
            return None, "unknown"
        try:
            v = int(self._msg_long(self._pi, self._sel_ts))
            return v, THERMAL_NAMES.get(v, f"state_{v}")
        except Exception:
            return None, "unknown"


class LlamaProcReader:
    def __init__(self) -> None:
        self._lib = None
        try:
            self._lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        except Exception:
            self._lib = None
        self._pid: Optional[int] = None
        self._last_scan = 0.0
        self._prev_ts = 0.0
        self._prev_pageins = 0
        self._prev_disk_bytes = 0

    def _find_pid(self, now: float) -> Optional[int]:
        if self._pid is not None:
            try:
                os.kill(self._pid, 0)
                if now - self._last_scan < 3.0:
                    return self._pid
            except OSError:
                self._pid = None
        self._last_scan = now
        try:
            out = subprocess.check_output(["pgrep", "-f", "llama-server.*--port 8080"], text=True).strip()
            if not out:
                out = subprocess.check_output(["pgrep", "-x", "llama-server"], text=True).strip()
            pids = [int(x) for x in out.splitlines() if x.strip().isdigit()]
            new_pid = pids[0] if pids else None
            if new_pid != self._pid:
                self._pid = new_pid
                self._prev_ts = 0.0
            return self._pid
        except Exception:
            self._pid = None
            return None

    def read(self, now: float) -> Dict[str, Any]:
        pid = self._find_pid(now)
        if pid is None or self._lib is None:
            return {"pid": pid}
        ri = _RusageInfoV4()
        rc = self._lib.proc_pid_rusage(pid, 4, ctypes.byref(ri))
        if rc != 0:
            self._pid = None
            return {"pid": None}
        out: Dict[str, Any] = {
            "pid": pid,
            "phys_gb": round(ri.ri_phys_footprint / (1024 ** 3), 2),
            "rss_gb": round(ri.ri_resident_size / (1024 ** 3), 2),
            "pageins": int(ri.ri_pageins),
            "disk_read_mb": round(ri.ri_diskio_bytesread / (1024 ** 2), 2),
        }
        if self._prev_ts > 0 and now > self._prev_ts:
            dt = now - self._prev_ts
            dp = max(0, int(ri.ri_pageins) - self._prev_pageins)
            db = max(0, int(ri.ri_diskio_bytesread) - self._prev_disk_bytes)
            out["pageins_s"] = round(dp / dt, 1)
            out["disk_read_mb_s"] = round((db / (1024 ** 2)) / dt, 2)
        self._prev_ts = now
        self._prev_pageins = int(ri.ri_pageins)
        self._prev_disk_bytes = int(ri.ri_diskio_bytesread)
        return out


class SysMemReader:
    def __init__(self) -> None:
        self._prev_ts = 0.0
        self._prev_pageins = 0
        self._prev_swapins = 0

    def read(self, now: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            sw = subprocess.check_output(
                ["sysctl", "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).splitlines()
            if len(sw) >= 1:
                m = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw[0])
                if m:
                    val = float(m.group(1))
                    out["swap_used_mb"] = round(val * 1024.0 if m.group(2) == "G" else val, 1)
            if len(sw) >= 2 and sw[1].strip().isdigit():
                lvl = int(sw[1].strip())
                out["pressure_level"] = lvl
                out["pressure"] = PRESSURE_NAMES.get(lvl, f"lvl_{lvl}")
        except Exception:
            pass

        try:
            vm = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL)
            pm = re.search(r"page size of (\d+) bytes", vm)
            page_sz = int(pm.group(1)) if pm else 16384
            vals: Dict[str, int] = {}
            for line in vm.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                v = v.strip().rstrip(".")
                if v.isdigit():
                    vals[k.strip()] = int(v)
            gib = 1024 ** 3
            if "Pages wired down" in vals:
                out["wired_gb"] = round(vals["Pages wired down"] * page_sz / gib, 2)
            if "Pages occupied by compressor" in vals:
                out["compressed_gb"] = round(vals["Pages occupied by compressor"] * page_sz / gib, 2)
            if "Pages free" in vals:
                out["free_gb"] = round(vals["Pages free"] * page_sz / gib, 2)
            pi = vals.get("Pageins", 0)
            si = vals.get("Swapins", 0)
            out["pageins"] = pi
            out["swapins"] = si
            if self._prev_ts > 0 and now > self._prev_ts:
                dt = now - self._prev_ts
                dpi = max(0, pi - self._prev_pageins)
                dsi = max(0, si - self._prev_swapins)
                out["pagein_mb_s"] = round((dpi * page_sz / (1024 ** 2)) / dt, 2)
                out["swapin_mb_s"] = round((dsi * page_sz / (1024 ** 2)) / dt, 2)
            self._prev_ts = now
            self._prev_pageins = pi
            self._prev_swapins = si
        except Exception:
            pass
        return out


def read_gpu_stats() -> Dict[str, Any]:
    try:
        io = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        m = re.search(r'"PerformanceStatistics"\s*=\s*\{([^}]+)\}', io)
        if not m:
            return {}
        body = m.group(1)
        out: Dict[str, Any] = {}
        for key, dst, scale in [
            ("Device Utilization %", "util_pct", 1),
            ("Renderer Utilization %", "renderer_pct", 1),
            ("Tiler Utilization %", "tiler_pct", 1),
            ("In use system memory", "in_use_gb", 1024 ** 3),
            ("Alloc system memory", "alloc_gb", 1024 ** 3),
            ("recoveryCount", "recoveries", 1),
        ]:
            km = re.search(rf'"{re.escape(key)}"=(\d+)', body)
            if km:
                val = int(km.group(1))
                out[dst] = round(val / scale, 2) if scale > 1 else val
        return out
    except Exception:
        return {}


def read_slots(llama_url: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{llama_url.rstrip('/')}/slots", timeout=0.25) as r:
            slots = json.loads(r.read())
        if not isinstance(slots, list) or not slots:
            return {"online": True, "active": False}
        s0 = slots[0]
        return {
            "online": True,
            "active": bool(s0.get("is_processing")),
            "id_task": s0.get("id_task"),
            "n_ctx": s0.get("n_ctx"),
            "n_decoded": s0.get("next_token", [{}])[0].get("n_decoded") if isinstance(s0.get("next_token"), list) and s0.get("next_token") else None,
        }
    except Exception:
        return {"online": False, "active": False}


class TelemetryCollector:
    def __init__(self, llama_url: str = DEFAULT_URL) -> None:
        self.llama_url = llama_url
        self.thermal = ThermalReader()
        self.proc = LlamaProcReader()
        self.mem = SysMemReader()

    def sample(self) -> Dict[str, Any]:
        now = time.time()
        th_code, th_name = self.thermal.read()
        gpu = read_gpu_stats()
        mem = self.mem.read(now)
        llama = self.proc.read(now)
        slot = read_slots(self.llama_url)
        return {
            "ts": round(now, 3),
            "iso": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
            "thermal": th_name,
            "thermal_code": th_code,
            "gpu": gpu,
            "mem": mem,
            "llama": llama,
            "slot": slot,
        }


def write_latest(path: Path, snap: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap, separators=(",", ":")))
    os.replace(tmp, path)


def append_log(path: Path, snap: Dict[str, Any]) -> None:
    try:
        if path.exists() and path.stat().st_size >= MAX_LOG_BYTES:
            bak = path.with_suffix(".jsonl.1")
            if bak.exists():
                bak.unlink()
            path.rename(bak)
        with path.open("a") as f:
            f.write(json.dumps(snap, separators=(",", ":")) + "\n")
    except Exception:
        pass


def run_daemon(args: argparse.Namespace) -> None:
    col = TelemetryCollector(args.url)
    running = True

    def stop(_sig, _frm):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    active_until = 0.0
    while running:
        t0 = time.monotonic()
        snap = col.sample()
        write_latest(Path(args.latest), snap)
        append_log(Path(args.log), snap)
        is_active = bool(snap["slot"].get("active")) or (snap["gpu"].get("util_pct") or 0) >= 40
        if is_active:
            active_until = t0 + 2.0
        period = 0.20 if t0 < active_until else 1.00
        dt = time.monotonic() - t0
        if dt < period and running:
            time.sleep(period - dt)


def run_watch(args: argparse.Namespace) -> None:
    col = TelemetryCollector(args.url)
    try:
        while True:
            s = col.sample()
            g = s["gpu"]
            m = s["mem"]
            l = s["llama"]
            sl = s["slot"]
            line = (
                f"[{s['iso'][11:19]}] "
                f"GPU {g.get('util_pct', '?'):>3}% ({g.get('in_use_gb', '?')}G) | "
                f"Therm {s['thermal']:<8} | "
                f"Mem {m.get('pressure', '?'):<6} wired={m.get('wired_gb', '?')}G comp={m.get('compressed_gb', '?')}G swap={m.get('swap_used_mb', '?')}M pi={m.get('pagein_mb_s', 0)}MB/s | "
                f"llama pid={l.get('pid')} rss={l.get('rss_gb', '?')}G ssd={l.get('disk_read_mb_s', 0)}MB/s | "
                f"slot={'BUSY' if sl.get('active') else ('idle' if sl.get('online') else 'down')}"
            )
            print(line, flush=True)
            time.sleep(0.5 if sl.get("active") else 1.0)
    except KeyboardInterrupt:
        pass


# ── Analyzer ──────────────────────────────────────────────────────────────

def _load_turns(turns_path: Path, sessions_dir: Path, limit: int) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    if turns_path.exists():
        for line in turns_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                turns.append(json.loads(line))
            except Exception:
                pass
    if turns:
        return turns[-limit:]

    # Fallback: extract completed assistant turns from chat-agent/sessions/*.json
    if sessions_dir.exists():
        for f in sorted(glob.glob(str(sessions_dir / "*.json"))):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            msgs = d.get("messages", [])
            for i, m in enumerate(msgs):
                if m.get("role") != "assistant" or not m.get("timings"):
                    continue
                t = m["timings"]
                pn = t.get("predicted_n") or 0
                pm = t.get("predicted_ms") or 0
                if pn <= 0:
                    continue
                dn = t.get("draft_n") or 0
                da = t.get("draft_n_accepted") or 0
                steps = max(1, pn - da)
                prev_user = msgs[i - 1]["content"] if i > 0 and msgs[i - 1].get("role") == "user" else ""
                if isinstance(prev_user, list):
                    prev_user = " ".join(p.get("text", "") for p in prev_user if isinstance(p, dict))
                ts_ms = m.get("timestamp") or 0
                turns.append({
                    "ts": datetime.fromtimestamp(ts_ms / 1000).isoformat(timespec="seconds") if ts_ms else "?",
                    "unix_ts": ts_ms / 1000.0 if ts_ms else 0.0,
                    "duration_ms": t.get("elapsed_ms") or pm,
                    "ttft_ms": t.get("ttft_ms"),
                    "prompt_n": t.get("prompt_n") or 0,
                    "prompt_ms": t.get("prompt_ms") or 0,
                    "cache_n": t.get("cache_n") or 0,
                    "predicted_n": pn,
                    "predicted_ms": pm,
                    "predicted_tps": round(1000.0 * pn / pm, 1) if pm > 0 else t.get("predicted_per_second"),
                    "draft_n": dn,
                    "draft_accepted": da,
                    "accept_pct": round(100.0 * da / dn, 1) if dn > 0 else None,
                    "steps": steps,
                    "steps_per_sec": round(1000.0 * steps / pm, 1) if pm > 0 else None,
                    "ms_per_step": round(pm / steps, 1) if pm > 0 else None,
                    "tok_per_step": round(pn / steps, 2),
                    "avg_gear": round(dn / steps, 2) if dn > 0 else None,
                    "reasoning_chars": len(m.get("reasoning") or ""),
                    "content_chars": len(m.get("content") or ""),
                    "prompt_preview": str(prev_user).replace("\n", " ")[:44],
                    "source": "session",
                })
    return turns[-limit:]


def _load_hw_log(log_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not log_path.exists():
        return rows
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def _expected_ms_per_step(avg_g: Optional[float]) -> float:
    # Measured M4 Pro Qwen4-35B-A3B AD-IQ2_XS idle benchmark curve:
    # t_base ~14.5 ms + ~4.1 ms per drafted token (verify + 0.95 ms MTP draft)
    g = avg_g if (avg_g is not None and avg_g > 0) else 2.5
    return 14.5 + 4.1 * min(g, 7.0)


def _diagnose_turn(t: Dict[str, Any], hw_win: List[Dict[str, Any]]) -> Tuple[List[str], Dict[str, Any]]:
    tags: List[str] = []
    meta: Dict[str, Any] = {}

    # Combine embedded turn hw_delta (captured directly by chat-agent) + telemetry.jsonl window
    hw_delta = t.get("hw_delta") or {}
    ssd_mb = hw_delta.get("llama_disk_read_mb")
    llama_pi = hw_delta.get("llama_pageins")
    therm_max = hw_delta.get("thermal_max")
    pressure_max = hw_delta.get("pressure_max")
    gpu_peak = hw_delta.get("gpu_util_max")

    if hw_win:
        th_codes = [x.get("thermal_code") for x in hw_win if x.get("thermal_code") is not None]
        if th_codes:
            mx = max(th_codes)
            therm_max = THERMAL_NAMES.get(mx, str(mx))
        pr_lvls = [x.get("mem", {}).get("pressure_level") for x in hw_win if x.get("mem", {}).get("pressure_level") is not None]
        if pr_lvls:
            pressure_max = PRESSURE_NAMES.get(max(pr_lvls), str(max(pr_lvls)))
        g_utils = [x.get("gpu", {}).get("util_pct") for x in hw_win if x.get("gpu", {}).get("util_pct") is not None]
        if g_utils:
            gpu_peak = max(g_utils)
        # Compute llama SSD read delta across the window if not already in hw_delta
        reads = [x.get("llama", {}).get("disk_read_mb") for x in hw_win if x.get("llama", {}).get("disk_read_mb") is not None]
        if len(reads) >= 2 and ssd_mb is None:
            ssd_mb = round(max(0.0, reads[-1] - reads[0]), 1)
        pis = [x.get("llama", {}).get("pageins") for x in hw_win if x.get("llama", {}).get("pageins") is not None]
        if len(pis) >= 2 and llama_pi is None:
            llama_pi = max(0, pis[-1] - pis[0])

    meta["ssd_mb"] = ssd_mb
    meta["llama_pi"] = llama_pi
    meta["therm"] = therm_max
    meta["pressure"] = pressure_max
    meta["gpu_peak"] = gpu_peak

    # 1. Cold mmap / abnormal SSD page-in diagnosis
    # Note: Qwen4's 11.5 GB lazy-mmap PLE table normally streams ~150-260 KB/tok overlapped
    # via 0033/0036/0041 async prefetch; flag only abnormal eviction/thrashing spikes.
    prompt_n = t.get("prompt_n") or 0
    prompt_ms = t.get("prompt_ms") or 0
    ttft_ms = t.get("ttft_ms") or 0
    total_toks = max(1, prompt_n + (t.get("predicted_n") or 0))
    ssd_kb_tok = (ssd_mb * 1024.0 / total_toks) if ssd_mb is not None else None
    if ssd_mb is not None and ((ssd_kb_tok > 380.0 and ssd_mb >= 40.0) or (total_toks < 200 and ssd_mb >= 80.0)):
        tags.append(f"SSD_EVICT({ssd_mb:.0f}MB,{ssd_kb_tok:.0f}K/t)")
    elif prompt_n > 0 and prompt_ms > 0 and (prompt_ms / prompt_n) > 25.0 and prompt_ms > 800:
        tags.append(f"COLD_PREFILL({prompt_ms/1000:.1f}s/{prompt_n}t)")
    elif ttft_ms and ttft_ms > 1200 and prompt_n < 100:
        tags.append(f"COLD_TTFT({ttft_ms/1000:.1f}s)")

    # 2. Thermal / memory pressure
    if therm_max and therm_max not in ("nominal", "unknown"):
        tags.append(f"THERMAL({therm_max})")
    if pressure_max and pressure_max not in ("normal", "unknown"):
        tags.append(f"MEM_PRESSURE({pressure_max})")

    # 3. Step-rate tax vs idle M4 Pro curve
    ms_st = t.get("ms_per_step")
    avg_g = t.get("avg_gear")
    if ms_st and ms_st > 0 and (t.get("predicted_n") or 0) >= 32:
        exp_ms = _expected_ms_per_step(avg_g)
        ratio = ms_st / exp_ms
        if ratio >= 1.10:
            pct = round((ratio - 1.0) * 100)
            tags.append(f"SLOW_STEP(+{pct}% vs idle)")

    # 4. Speculator acceptance / entropy
    acc = t.get("accept_pct")
    tst = t.get("tok_per_step")
    if acc is not None and acc < 60.0 and (t.get("predicted_n") or 0) >= 32:
        tags.append(f"LOW_SPEC({acc:.0f}%,{tst:.2f}t/st)")

    # 5. Thinking ratio
    rc = t.get("reasoning_chars") or 0
    cc = t.get("content_chars") or 0
    if rc > 0 and (rc + cc) > 0 and rc / (rc + cc) >= 0.45:
        tags.append(f"THINK({round(100*rc/(rc+cc))}%)")

    if not tags:
        tags.append("OK")
    return tags, meta


def run_analyze(args: argparse.Namespace) -> None:
    turns = _load_turns(Path(args.turns), Path(args.sessions), args.analyze)
    if not turns:
        print("No turns found in chat-agent/turns.jsonl or chat-agent/sessions/.")
        return
    hw_log = _load_hw_log(Path(args.log))

    hdr = f"{'#':>2} {'time':<8} {'tok/s':>6} {'st/s':>5} {'ms/st':>5} {'t/st':>5} {'acc':>5} {'avgG':>5} {'TTFT':>7} {'gen':>5} {'SSD':>6} {'thrm':<5}  diagnosis / prompt"
    print(hdr)
    print("-" * len(hdr))

    tps_list, sts_list, tst_list, acc_list = [], [], [], []
    cause_counts: Dict[str, int] = {}

    for idx, t in enumerate(turns, 1):
        end_ts = t.get("unix_ts") or 0.0
        dur_s = (t.get("duration_ms") or t.get("predicted_ms") or 0.0) / 1000.0
        start_ts = end_ts - dur_s - 0.5
        hw_win = [x for x in hw_log if start_ts <= (x.get("ts") or 0.0) <= end_ts + 0.5] if (end_ts and hw_log) else []

        tags, meta = _diagnose_turn(t, hw_win)
        for tg in tags:
            k = tg.split("(", 1)[0]
            cause_counts[k] = cause_counts.get(k, 0) + 1

        tps = t.get("predicted_tps")
        sts = t.get("steps_per_sec")
        mst = t.get("ms_per_step")
        tst = t.get("tok_per_step")
        acc = t.get("accept_pct")
        avgg = t.get("avg_gear")
        ttft = t.get("ttft_ms")
        gen = t.get("predicted_n") or 0

        if gen >= 32:
            if tps: tps_list.append(tps)
            if sts: sts_list.append(sts)
            if tst: tst_list.append(tst)
            if acc is not None: acc_list.append(acc)

        tstr = str(t.get("ts", "?"))
        tm = tstr[11:19] if len(tstr) >= 19 else tstr[:8]
        ssd_s = f"{meta['ssd_mb']:.0f}M" if meta.get("ssd_mb") is not None else "-"
        thm_s = (meta.get("therm") or "-")[:5]
        ttft_s = f"{ttft/1000:.2f}s" if (ttft and ttft >= 1000) else (f"{ttft:.0f}ms" if ttft else "-")
        prev = (t.get("prompt_preview") or "").strip()[:30]
        print(
            f"{idx:>2} {tm:<8} "
            f"{(f'{tps:.1f}' if tps else '-'):>6} "
            f"{(f'{sts:.1f}' if sts else '-'):>5} "
            f"{(f'{mst:.1f}' if mst else '-'):>5} "
            f"{(f'{tst:.2f}' if tst else '-'):>5} "
            f"{(f'{acc:.0f}%' if acc is not None else '-'):>5} "
            f"{(f'G{avgg:.1f}' if avgg else '-'):>5} "
            f"{ttft_s:>7} {gen:>5} {ssd_s:>6} {thm_s:<5}  "
            f"{', '.join(tags)}  | {prev}"
        )

    if tps_list:
        print("\nSummary (turns >= 32 gen tok):")
        print(
            f"  mean tok/s = {statistics.mean(tps_list):.1f}  "
            f"(st/s = {statistics.mean(sts_list):.1f}, "
            f"tok/step = {statistics.mean(tst_list):.2f}, "
            f"acc = {statistics.mean(acc_list):.1f}%)"
        )
        print("  ref M4 Pro benchmarks: T=0 main 118.1 | T=1 main 105.8 | T=1 think 97.0 | T=1 mixed 92.7")
        print("  flags:", ", ".join(f"{k}={v}" for k, v in sorted(cause_counts.items(), key=lambda kv: -kv[1])))
        if not hw_log:
            print("  note: tools/telemetry.jsonl not found — run `make telemetry` for 5 Hz GPU/thermal/page-in curves.")


def main() -> None:
    ap = argparse.ArgumentParser(description="M4 Pro macOS hardware & turn telemetry")
    ap.add_argument("--once", action="store_true", help="Print one JSON hardware snapshot")
    ap.add_argument("--daemon", action="store_true", help="Run background collector")
    ap.add_argument("--watch", action="store_true", help="Live terminal monitor")
    ap.add_argument("--analyze", nargs="?", const=15, type=int, help="Analyze last N turns")
    ap.add_argument("--url", default=DEFAULT_URL, help="llama-server base URL")
    ap.add_argument("--log", default=str(DEFAULT_LOG), help="Telemetry JSONL log path")
    ap.add_argument("--latest", default=str(DEFAULT_LATEST), help="Latest snapshot JSON path")
    ap.add_argument("--turns", default=str(DEFAULT_TURNS), help="chat-agent turns.jsonl path")
    ap.add_argument("--sessions", default=str(DEFAULT_SESSIONS), help="chat-agent sessions dir")
    args = ap.parse_args()

    if args.once:
        snap = TelemetryCollector(args.url).sample()
        print(json.dumps(snap))
    elif args.daemon:
        run_daemon(args)
    elif args.watch:
        run_watch(args)
    elif args.analyze is not None:
        run_analyze(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
