"""Simulator throughput on this machine: load, fork (save + load + reseed) and step costs.

The label engine forks every decision state K x M times and steps each branch H days, so these three
numbers size every labelling run. ``measure`` times a fresh start state; with ``log`` it first replays an
action log to its end, so the timings reflect a grown network (vehicles and stations slow the step).

Subcommands (``rh17m bench <name>``): ``step`` A/Bs an engine binary against the stock one, ``determinism``
checks a binary reaches the same game state as the stock one, ``pool`` checks a game loaded into a reused
server is the game a fresh server gives, ``labels`` reports the labelling rate of the last N minutes. Without a subcommand, ``rh17m bench <task_dir>`` runs ``measure``.
"""

from __future__ import annotations

import contextlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from railhead.replay import replay
from railhead.world import World

DATA = Path(__file__).resolve().parents[2] / "data"
PINNED_STATE = "arena-train-0201.teacher-claude-opus-5-5.w031"  # 148 vehicles: the reference mid-game state


def _timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def measure(task_dir: Path, log: Path | None = None, days: int = 365, forks: int = 3) -> dict:
    """Time one load, ``forks`` reseeded forks and a ``days`` step on each fork. Returns seconds and
    game-days per second."""
    task_dir = Path(task_dir)
    with tempfile.TemporaryDirectory(prefix="rh17m-bench-") as tmp:
        tmp = Path(tmp)
        if log is None:
            world, load_s = _timed(lambda: World.load(tmp / "base", task_dir / "start.sav"))
        else:
            res, load_s = _timed(lambda: replay(task_dir / "start.sav", Path(log), tmp / "base", keep_open=True))
            if not res.valid or res.world is None:
                raise RuntimeError(f"replay diverged: {res.divergences[:2]}")
            world = res.world
        try:
            vehicles = len(world.call("vehicles"))
            fork_s, step_s = [], []
            for i in range(forks):
                child, s = _timed(lambda i=i: world.fork(tmp / f"fork{i}", reseed=1000 + i))
                fork_s.append(s)
                try:
                    _, s = _timed(lambda child=child: child.step(days=days))
                    step_s.append(s)
                finally:
                    child.close()
        finally:
            world.close()
    step_med = statistics.median(step_s)
    return {"task": task_dir.name, "replayed": log is not None, "vehicles": vehicles, "days": days,
            "load_or_replay_s": round(load_s, 3), "fork_s_median": round(statistics.median(fork_s), 3),
            "step_s_median": round(step_med, 3), "game_days_per_s": round(days / step_med, 1),
            "rollout_s": round(statistics.median(fork_s) + step_med, 3)}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    sub = {"determinism": _determinism_main, "labels": _labels_main, "step": _step_main,
           "pipeline": _pipeline_main, "compare-labels": _compare_labels_main, "pool": _pool_main}
    if argv and argv[0] in sub:
        return sub[argv[0]](argv[1:])
    return _measure_main(argv)


def _measure_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench", description=__doc__)
    p.add_argument("task_dir", type=Path)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--forks", type=int, default=3)
    a = p.parse_args(argv)
    print(json.dumps(measure(a.task_dir, a.log, a.days, a.forks)))
    return 0


def measure_rpc(task_dir: Path, n: int = 200) -> dict:
    """Latency of the pieces a label job is made of: server start (World.load), one GameScript round trip
    (``state``), a dry-run airport quote (what site searches issue by the hundred), a savegame write, and a
    one-day step. Medians in milliseconds."""
    task_dir = Path(task_dir)
    with tempfile.TemporaryDirectory(prefix="rh17m-rpc-") as tmp:
        tmp = Path(tmp)
        world, load_s = _timed(lambda: World.load(tmp / "w", task_dir / "start.sav"))
        try:
            towns = world.call("towns")
            tile = int(towns[0]["tile"])
            from railhead.actions import to_gs

            method, args = to_gs("air.airport", {"tile": tile, "type": "large", "join_station": -1, "dry_run": True})
            rt, quote, step1 = [], [], []
            for _ in range(n):
                rt.append(_timed(lambda: world.call("state"))[1])
            for _ in range(min(n, 100)):
                t0 = time.perf_counter()
                with contextlib.suppress(Exception):  # a refused site still costs a round trip
                    world.call(method, **args)
                quote.append(time.perf_counter() - t0)
            save_s = statistics.median(_timed(lambda i=i: world.save(tmp / f"s{i}.sav"))[1] for i in range(5))
            for _ in range(20):
                step1.append(_timed(lambda: world.step(days=1))[1])
        finally:
            world.close()
    def med(xs):
        return round(1e3 * statistics.median(xs), 2)

    return {"server_start_ms": round(1e3 * load_s, 1), "gs_roundtrip_ms": med(rt), "airport_quote_ms": med(quote),
            "save_ms": round(1e3 * save_s, 1), "step_1day_ms": med(step1)}


def measure_save_formats(task_dir: Path, formats=("lzma", "zlib", "zlib:1", "lzo", "none"), state: Path | None = None) -> list[dict]:
    """Save, size and server start (load) cost per OpenTTD ``savegame_format``. The format does not change the
    game state (replays and checksums are unaffected), only how fast forks write and read their savegames.
    ``state`` is a grown savegame to measure on (default: the task's start)."""
    import railhead.server as S

    src = Path(state) if state else Path(task_dir) / "start.sav"
    out = []
    base = {k: dict(v) for k, v in S.BASE_SETTINGS.items()}
    try:
        for fmt in formats:
            S.BASE_SETTINGS.clear()
            S.BASE_SETTINGS.update({k: dict(v) for k, v in base.items()})
            S.BASE_SETTINGS.setdefault("misc", {})["savegame_format"] = fmt
            with tempfile.TemporaryDirectory(prefix="rh17m-fmt-") as tmp:
                tmp = Path(tmp)
                w = World.load(tmp / "w0", src)
                try:
                    saves = []
                    for i in range(3):
                        saves.append(_timed(w.save, tmp / f"s{i}.sav")[1])
                    size = (tmp / "s0.sav").stat().st_size
                finally:
                    w.close()
                loads, check = [], None
                for i in range(3):
                    w2, s = _timed(World.load, tmp / f"l{i}", tmp / "s0.sav")
                    loads.append(s)
                    try:
                        if i == 0:  # same future from every format: the format only changes the bytes
                            w2.step(days=30)
                            check = w2.call("checksum")
                    finally:
                        w2.close()
            out.append({"format": fmt, "save_ms": round(1e3 * statistics.median(saves)),
                                                "start_from_save_ms": round(1e3 * statistics.median(loads)), "size_kb": size // 1024,
                        "checksum_after_30d": check})
    finally:
        S.BASE_SETTINGS.clear()
        S.BASE_SETTINGS.update(base)
    return out


def measure_startup(savegame: Path, n: int = 5, hello_retry_s: float | None = None) -> dict:
    """Server start phases: process up and admin port answering (OpenTTDServer.start), then the World
    handshake (admin join, GameScript ``hello``, gamespeed). ``hello_retry_s`` replaces the bridge's 1 s
    hello timeout (a hello sent before the GameScript VM starts is dropped and waits out the full timeout)."""
    import railhead.bridge as Bmod
    from railhead.server import OpenTTDServer, ServerConfig

    orig = Bmod.Bridge.wait_ready

    def fast_wait(self, timeout: float = 30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self.hello = self.call("hello", timeout=hello_retry_s)
                return self.hello
            except TimeoutError:
                continue
        raise TimeoutError("RailheadBridge GameScript did not answer hello")

    if hello_retry_s is not None:
        Bmod.Bridge.wait_ready = fast_wait
    proc_s, world_s = [], []
    try:
        for i in range(n):
            with tempfile.TemporaryDirectory(prefix="rh17m-start-") as tmp:
                cfg = ServerConfig()
                cfg.savegame = Path(savegame).resolve()
                server, s1 = _timed(OpenTTDServer(Path(tmp) / "w", cfg).start)
                world, s2 = _timed(World, server)
                world.close()
                proc_s.append(s1)
                world_s.append(s2)
    finally:
        Bmod.Bridge.wait_ready = orig
    return {"hello_retry_s": hello_retry_s, "process_ms": round(1e3 * statistics.median(proc_s)),
            "handshake_ms": round(1e3 * statistics.median(world_s)),
            "total_ms": round(1e3 * statistics.median([a + b for a, b in zip(proc_s, world_s, strict=True)]))}


def measure_reload(savegame: Path, n: int = 5) -> dict:
    """Load a savegame into an already running server (console ``load``) instead of starting a new one, and
    check the bridge still answers with the reloaded state. Returns timings and whether the reloaded world
    matches a freshly started one (checksum)."""
    import shutil

    with tempfile.TemporaryDirectory(prefix="rh17m-reload-") as tmp:
        tmp = Path(tmp)
        w = World.load(tmp / "w", savegame)
        try:
            ref = w.call("checksum")
            w.step(days=30)  # move away so a successful reload is visible
            shutil.copy(savegame, w.server.save_dir / "reload_probe.sav")
            times, ok = [], []
            for _ in range(n):
                t0 = time.perf_counter()
                out = w.admin.rcon("load reload_probe.sav")
                w.bridge.wait_ready(timeout=30)
                w.set_speed(0)
                times.append(time.perf_counter() - t0)
                ok.append(w.call("checksum") == ref)
                w.step(days=30)
        finally:
            w.close()
    return {"reload_ms": round(1e3 * statistics.median(times)), "matches_fresh_load": all(ok), "rcon": out[:2]}


@contextlib.contextmanager
def engine(binary: Path | None):
    """Start every server inside the block from ``binary`` (railhead's ``RAILHEAD_OPENTTD``); ``None`` leaves
    the engine selection as it is."""
    if binary is None:
        yield
        return
    old = os.environ.get("RAILHEAD_OPENTTD")
    os.environ["RAILHEAD_OPENTTD"] = str(binary)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("RAILHEAD_OPENTTD", None)
        else:
            os.environ["RAILHEAD_OPENTTD"] = old


def stock_engine() -> Path:
    """The engine a plain run uses (railhead's default search), whatever ``RAILHEAD_OPENTTD`` says: the
    reference arm of every A/B must not be the variant that a launch script exported."""
    from railhead.engine import find_openttd

    old = os.environ.pop("RAILHEAD_OPENTTD", None)
    try:
        return find_openttd()
    finally:
        if old is not None:
            os.environ["RAILHEAD_OPENTTD"] = old


def measure_step(savegame: Path, prefix: tuple[str, ...] = (), binary: Path | None = None, days: int = 91,
                 n: int = 3) -> dict:
    """ms per game day for a loaded state, with the server launched under ``prefix`` (e.g.
    ``taskpolicy -a -l 0``; it replaces sched's ``taskpolicy -a``) and/or a different engine ``binary``. The
    dedicated driver polls stdin with a 1 us ``select`` every tick, so how macOS schedules that timer (QoS,
    timer coalescing) shows up directly in the step cost."""
    from railhead import server as srv

    from rh17m import sched

    orig = srv.OpenTTDServer.command

    def command(self):
        cmd = orig(self)
        if prefix:
            if cmd[:len(sched.PREFIX)] == sched.PREFIX:
                cmd = cmd[len(sched.PREFIX):]
            cmd = [*prefix, *cmd]
        return cmd

    srv.OpenTTDServer.command = command
    try:
        with engine(binary), tempfile.TemporaryDirectory(prefix="rh17m-step-") as tmp:
            w = World.load(Path(tmp) / "w", savegame)
            try:
                times = [_timed(lambda: w.step(days=days))[1] for _ in range(n)]
            finally:
                w.close()
    finally:
        srv.OpenTTDServer.command = orig
    return {"prefix": " ".join(prefix), "binary": str(binary or "default"),
            "ms_per_day": round(1e3 * statistics.median(times) / days, 2)}


def compare_step(savegame: Path, variant: Path | None = None, prefix: tuple[str, ...] = (), repeat: int = 3,
                 days: int = 91, stock: Path | None = None) -> dict:
    """``measure_step`` of the stock engine vs a variant (another binary and/or a launch ``prefix``), one
    fresh load and one ``days`` step per arm per repeat, arms alternating so drift hits both. ``ratio`` is
    variant over stock ms/day (< 1 = faster). ``stock`` names another reference engine, to compare two
    variants head to head."""
    stock = stock or stock_engine()
    ms: dict[str, list[float]] = {"stock": [], "variant": []}
    for _ in range(repeat):
        ms["stock"].append(measure_step(savegame, binary=stock, days=days, n=1)["ms_per_day"])
        ms["variant"].append(measure_step(savegame, prefix=tuple(prefix), binary=variant or stock, days=days,
                                          n=1)["ms_per_day"])
    a, b = statistics.median(ms["stock"]), statistics.median(ms["variant"])
    return {"save": Path(savegame).name, "days": days, "repeat": repeat, "stock_binary": str(stock),
            "variant_binary": str(variant or stock), "variant_prefix": " ".join(prefix), "stock": ms["stock"],
            "variant": ms["variant"], "stock_ms_per_day": a, "variant_ms_per_day": b, "ratio": round(b / a, 4),
            "faster_pct": round(100 * (1 - b / a), 1)}


def _step_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench step", description=compare_step.__doc__)
    p.add_argument("--binary", type=Path, default=None, help="variant engine (default: the stock engine)")
    p.add_argument("--stock", type=Path, default=None, help="reference engine (default: railhead's stock one)")
    p.add_argument("--prefix", default="", help='variant launch prefix, e.g. "taskpolicy -a -l 0"')
    p.add_argument("--save", type=Path, default=DATA / "states" / f"{PINNED_STATE}.sav")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--days", type=int, default=91)
    a = p.parse_args(argv)
    if a.binary is None and not a.prefix:
        p.error("give a variant: --binary and/or --prefix")
    for b in (a.binary, a.stock):
        if b is not None and not b.is_file():
            p.error(f"no such engine binary: {b}")
    # A relative path would be resolved against each server's work directory, not this one.
    binary, stock = (b.resolve() if b is not None else None for b in (a.binary, a.stock))
    res = compare_step(a.save, binary, tuple(a.prefix.split()), a.repeat, a.days, stock)
    print(f"stock   {res['stock_ms_per_day']:7.2f} ms/day  {res['stock']}")
    print(f"variant {res['variant_ms_per_day']:7.2f} ms/day  {res['variant']}")
    print(f"ratio {res['ratio']:.3f}  ({res['faster_pct']:+.1f}% faster)")
    print(json.dumps(res))
    return 0


# ---------------------------------------------------------------- determinism

def pick_saves(root: Path, n: int = 5, pinned: str | None = PINNED_STATE) -> list[Path]:
    """At most ``n`` saves spanning the vehicle counts in ``root`` (read from the states' json, no loading):
    the ``pinned`` state if present, then evenly spaced distinct counts from the emptiest to the busiest.
    Ordered by vehicle count; the choice among equal counts is the first state id."""
    root = Path(root)
    by_count: dict[int, list[str]] = {}
    for meta in sorted(root.glob("*.json")):
        if meta.name.endswith(".error.json") or not meta.with_suffix(".sav").exists():
            continue
        try:
            v = json.loads(meta.read_text()).get("vehicles")
        except (OSError, ValueError):
            continue
        if isinstance(v, int):
            by_count.setdefault(v, []).append(meta.stem)
    chosen: dict[int, str] = {}
    pin = next((c for c, ids in by_count.items() if pinned in ids), None)
    if pinned is not None and pin is not None:
        chosen[pin] = pinned
    counts = sorted(c for c in by_count if c not in chosen)
    want = n - len(chosen)
    if want >= len(counts):
        picks = counts
    elif want > 1:
        picks = [counts[round(i * (len(counts) - 1) / (want - 1))] for i in range(want)]
    else:
        picks = counts[-1:] if want == 1 else []  # a single pick goes to the busiest state
    for c in picks:
        chosen[c] = by_count[c][0]
    return [root / f"{chosen[c]}.sav" for c in sorted(chosen)]


def run_arm(save: Path, binary: Path, days: int, seed: int) -> dict:
    """Load ``save`` on engine ``binary``, reseed, step ``days``: the game's identity afterwards (checksum,
    tick count and the sha256 of an uncompressed savegame) and the wall seconds it took. The bridge checksum
    covers dates, money, loans and vehicles; the savegame also holds the map, the random state, every pool and
    the scripts, and two runs of one engine write it byte for byte the same (checked 2026-11-30)."""
    import hashlib

    from rh17m.labels import fast_saves

    t0 = time.perf_counter()
    with engine(binary), fast_saves("none"), tempfile.TemporaryDirectory(prefix="rh17m-det-") as tmp:
        w = World.load(Path(tmp) / "w", Path(save))
        try:
            out = w.admin.rcon(f"reseed {seed & 0xFFFFFFFF}")
            if not out or not out[0].startswith("Reseeded"):
                raise RuntimeError(f"engine lacks the reseed patch: {out!r}")
            w.step(days=days, timeout=3600)
            s = round(time.perf_counter() - t0, 1)  # the save below is not part of the step
            arm = {"checksum": w.call("checksum"), "ticks": w.state()["ticks"], "s": s}
            arm["save"] = hashlib.sha256(w.save(Path(tmp) / "after.sav").read_bytes()).hexdigest()
            return arm
        finally:
            w.close()


def mismatches(a: dict, b: dict) -> list[str]:
    """The game-state fields (checksum, ticks, and the full save when either arm carries one) in which two
    arms differ; wall time is not state."""
    keys = ["checksum", "ticks"] + (["save"] if "save" in a or "save" in b else [])
    return [k for k in keys if a.get(k) != b.get(k)]


def measure_determinism(saves: list[Path], binary: Path, days: int = 728, seed: int = 1,
                        variant_seed: int | None = None, stock: Path | None = None, arm=None) -> list[dict]:
    """Per save: the stock engine and ``binary`` each load it, reseed (``variant_seed``, default the same
    ``seed``: a different one is the negative control and must show up as a mismatch), step ``days`` and are
    compared. The engine does not change the game, so every row must be ``ok``."""
    arm = arm or run_arm
    stock = stock or stock_engine()
    rows = []
    for save in saves:
        a = arm(save, stock, days, seed)
        b = arm(save, binary, days, seed if variant_seed is None else variant_seed)
        bad = mismatches(a, b)
        meta = Path(save).with_suffix(".json")
        veh = json.loads(meta.read_text()).get("vehicles") if meta.exists() else None
        rows.append({"save": Path(save).name, "vehicles": veh, "days": days, "ok": not bad, "mismatch": bad,
                     "stock": a, "variant": b})
    return rows


def _identity(arm: dict) -> str:
    c = arm["checksum"]  # railhead's checksum is {date, h, ticks, vehicles}
    state = f"h={c['h']} date={c['date']} vehicles={c['vehicles']}" if isinstance(c, dict) else str(c)
    return f"{state} ticks={arm['ticks']}" + (f" save={arm['save'][:12]}" if arm.get("save") else "")


def _determinism_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench determinism", description=measure_determinism.__doc__)
    p.add_argument("--binary", type=Path, required=True, help="variant engine")
    p.add_argument("--stock", type=Path, default=None, help="reference engine (default: railhead's stock one)")
    p.add_argument("--days", type=int, default=728)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--variant-seed", type=int, default=None, help="negative control: reseed the variant arm differently")
    p.add_argument("--saves", nargs="*", type=Path, default=None, help="default: spread over data/states by vehicles")
    p.add_argument("--root", type=Path, default=DATA / "states")
    p.add_argument("--count", type=int, default=5, help="saves to pick when --saves is not given")
    p.add_argument("--list", action="store_true", help="print the saves that would be compared and exit")
    a = p.parse_args(argv)
    saves = a.saves if a.saves else pick_saves(a.root, a.count)
    if a.list:
        for s in saves:
            meta = Path(s).with_suffix(".json")
            print(Path(s).name, json.loads(meta.read_text()).get("vehicles") if meta.exists() else "?")
        return 0
    missing = [str(x) for x in [a.binary, *(a.saves or [])] if not Path(x).is_file()]
    if missing or not saves:
        p.error(f"not found: {', '.join(missing) or 'no saves under ' + str(a.root)}")
    stock = a.stock or stock_engine()
    print(f"stock    {stock}\nvariant  {a.binary}", flush=True)
    t0 = time.perf_counter()
    rows = []
    for save in saves:
        r = measure_determinism([save], a.binary, a.days, a.seed, a.variant_seed, stock)[0]
        rows.append(r)
        print(f"{'OK' if r['ok'] else 'MISMATCH':8} {r['save']}  veh={r['vehicles']}  {r['days']}d  "
              + (_identity(r["stock"]) if r["ok"] else
                 f"stock {_identity(r['stock'])}  variant {_identity(r['variant'])}  differs: {','.join(r['mismatch'])}")
              + f"  ({r['stock']['s']} s stock, {r['variant']['s']} s variant)", flush=True)
    good = sum(r["ok"] for r in rows)
    print(f"determinism: {good}/{len(rows)} saves identical over {a.days} days, "
          f"wall {time.perf_counter() - t0:.0f} s")
    return 0 if good == len(rows) else 1


# ---------------------------------------------------------------- labelling rate

def _aggregate(rows: list[dict], since_min: float) -> dict:
    def med(key: str, ndigits: int = 2):
        xs = [r[key] for r in rows if r[key] is not None]
        return round(statistics.median(xs), ndigits) if xs else None

    return {"states": len(rows), "states_per_h": round(len(rows) * 60 / since_min, 1),
            "rollouts": sum(r["rollouts"] for r in rows), "build_s_median": med("build_s"),
            "s_per_rollout_median": med("s_per_rollout"), "bridge_calls_median": med("bridge_calls"),
            "bridge_ms_median": med("bridge_ms", 1), "server_starts_median": med("server_starts", 1)}


def label_window(labels: Path, since_min: float = 25, now: float | None = None) -> dict:
    """The labelling rate of the last ``since_min`` minutes, from the records' mtimes: states, states/h,
    rollouts (aliases of hold excluded: they repeat its rollouts), and the medians per state of build_s,
    seconds per rollout ((total_s - build_s) / rollouts; states with no rollouts have none), the
    GameScript calls of the build phase and the OpenTTD processes the job started (records that carry them).
    ``by_seeds`` splits by the number of rollout seeds (1 = train, 3 = val/test)."""
    cutoff = (time.time() if now is None else now) - 60 * since_min
    rows = []
    for path in Path(labels).glob("*.json"):
        if path.name.endswith(".error.json") or path.name.startswith(("_", ".")):
            continue
        try:
            if path.stat().st_mtime < cutoff:
                continue
            rec = json.loads(path.read_text())
        except (OSError, ValueError):  # removed or half-written under us
            continue
        t = rec.get("timing") or {}
        rollouts = sum(len(o.get("rollouts") or []) for o in (rec.get("outcomes") or {}).values()
                       if "alias" not in o)
        build_s, total_s = t.get("build_s"), t.get("total_s")
        rows.append({"seeds": len(rec.get("seeds") or []), "rollouts": rollouts, "build_s": build_s,
                     "s_per_rollout": (total_s - build_s) / rollouts if rollouts and None not in (build_s, total_s)
                     else None, "bridge_calls": t.get("bridge_calls"), "bridge_ms": t.get("bridge_ms"),
                     "server_starts": t.get("server_starts")})
    out = {"since_min": since_min, **_aggregate(rows, since_min)}
    out["by_seeds"] = {k: _aggregate([r for r in rows if r["seeds"] == k], since_min)
                       for k in sorted({r["seeds"] for r in rows})}
    return out


def window_line(r: dict) -> str:
    """``label_window`` as one line (the watcher's log and the CLI's headline)."""
    def part(a: dict) -> str:
        s = f"{a['states']} states ({a['states_per_h']:.1f}/h), {a['rollouts']} rollouts"
        if a["build_s_median"] is not None:
            s += f", build {a['build_s_median']:.0f} s"
        if a["s_per_rollout_median"] is not None:
            s += f", {a['s_per_rollout_median']:.1f} s/rollout"
        if a["bridge_calls_median"] is not None:
            s += f", gs calls {a['bridge_calls_median']:.0f}"
        if a["server_starts_median"] is not None:
            s += f", starts {a['server_starts_median']:g}"
        return s

    return f"last {r['since_min']:g} min: {part(r)}" + "".join(
        f" | {k}-seed: {part(a)}" for k, a in r["by_seeds"].items())


def _labels_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench labels", description=label_window.__doc__)
    p.add_argument("--labels", type=Path, default=DATA / "labels")
    p.add_argument("--since-min", type=float, default=25)
    a = p.parse_args(argv)
    r = label_window(a.labels, a.since_min)
    print(window_line(r))
    print(json.dumps(r))
    return 0


# ---------------------------------------------------------------- pipelined site search

class SiteQuerier:
    """rhs1's querier over a real World. With ``pipelined`` it also has ``batch``, so ``candidate_sites``
    sends its dry-runs as one pipeline instead of one round trip per anchor."""

    def __init__(self, world, pipelined: bool) -> None:
        self.world = world
        if pipelined:
            self.batch = lambda calls: world.call_many(calls)

    def __call__(self, method: str, args: dict):
        return self.world.call(method, **args)


def measure_pipeline(savegame: Path, towns: int = 3, airport_type: str = "large") -> list[dict]:
    """``candidate_sites`` for the first ``towns`` towns of a real state, one round trip per anchor vs
    pipelined: the two must return the same sites; the rest is what pipelining saves."""
    from rhs1.builders.air import candidate_sites

    from rh17m import tracing

    rows = []
    with tempfile.TemporaryDirectory(prefix="rh17m-pipe-") as tmp:
        world = World.load(Path(tmp) / "w", Path(savegame))
        try:
            for town in world.call("towns")[:towns]:
                out: dict = {"town": town["id"]}
                for mode in ("sequential", "pipelined"):
                    before = tracing.bridge_totals()
                    t0 = time.perf_counter()
                    sites = candidate_sites(SiteQuerier(world, mode == "pipelined"), town, airport_type)
                    calls, _ = tracing.bridge_since(before)
                    out[mode] = {"ms": round(1e3 * (time.perf_counter() - t0), 1), "calls": calls, "sites": sites}
                out["same_sites"] = out["sequential"]["sites"] == out["pipelined"]["sites"]
                out["speedup"] = round(out["sequential"]["ms"] / max(out["pipelined"]["ms"], 1e-9), 1)
                rows.append(out)
        finally:
            world.close()
    return rows


def _pipeline_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench pipeline", description=measure_pipeline.__doc__)
    p.add_argument("--save", type=Path, default=DATA / "states" / f"{PINNED_STATE}.sav")
    p.add_argument("--towns", type=int, default=3)
    p.add_argument("--type", default="large")
    a = p.parse_args(argv)
    rows = measure_pipeline(a.save, a.towns, a.type)
    for r in rows:
        s, q = r["sequential"], r["pipelined"]
        print(f"town {r['town']:>4}  sequential {s['ms']:8.1f} ms {s['calls']:5d} calls | pipelined {q['ms']:7.1f} ms "
              f"{q['calls']:5d} calls | x{r['speedup']}  sites {len(s['sites'])}  same={r['same_sites']}")
    brief = [{k: r[k] for k in ("town", "same_sites", "speedup")} for r in rows]
    print(json.dumps(brief))
    return 0 if all(r["same_sites"] for r in rows) else 1


# ---------------------------------------------------------------- label equivalence

def _first_diff(a, b, path: str = "") -> str | None:
    """Path of the first difference between two JSON values (None when equal)."""
    if type(a) is not type(b):
        return path or "."
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}" if path else k
            if (d := _first_diff(a[k], b[k], f"{path}.{k}" if path else k)) is not None:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}[len]"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if (d := _first_diff(x, y, f"{path}[{i}]")) is not None:
                return d
        return None
    return None if a == b else (path or ".")


def compare_label_dirs(a: Path, b: Path, ignore: tuple[str, ...] = ("timing",)) -> dict:
    """Label records of the same states labelled two ways, compared except for ``ignore`` keys (wall times):
    options, builds and every rollout's net worth must match exactly for a change to be behaviour-neutral."""
    a, b = Path(a), Path(b)
    names = {p.stem for p in a.glob("*.json") if not p.name.endswith(".error.json")}
    other = {p.stem for p in b.glob("*.json") if not p.name.endswith(".error.json")}
    common = sorted(names & other)
    differing = []
    for s in common:
        ra = {k: v for k, v in json.loads((a / f"{s}.json").read_text()).items() if k not in ignore}
        rb = {k: v for k, v in json.loads((b / f"{s}.json").read_text()).items() if k not in ignore}
        if (d := _first_diff(ra, rb)) is not None:
            differing.append({"state": s, "first_diff": d})
    return {"common": len(common), "identical": len(common) - len(differing), "differing": differing,
            "only_a": sorted(names - other), "only_b": sorted(other - names)}


def _compare_labels_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench compare-labels", description=compare_label_dirs.__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    a = p.parse_args(argv)
    r = compare_label_dirs(a.a, a.b)
    print(json.dumps(r, indent=1))
    return 0 if r["common"] and not r["differing"] else 1


# ---------------------------------------------------------------- persistent server pool

def observe_game(world, days: int, seed: int) -> dict:
    """What a loaded game is, as the bridge sees it: the bound company, the checksum right after the load, the
    speed, a dry-run airport quote, a real route build between the first two towns (``build_affordable``), then
    a reseed and ``days`` of play (checksum, ticks, net worth). Two worlds from the same savegame must give the
    same observation however their servers got there."""
    import dataclasses

    from railhead.actions import to_gs
    from railhead.bridge import BridgeError

    from rh17m.labels import _net_worth, build_affordable

    out: dict = {"events_at_load": len(world.bridge.events), "speed": world.admin.rcon("gamespeed")[0],
                 "company": world.state()["company"], "checksum_at_load": world.call("checksum")}
    towns = world.call("towns")
    method, args = to_gs("air.airport", {"tile": int(towns[0]["tile"]), "type": "large", "join_station": -1,
                                         "dry_run": True})
    try:
        out["dry_run"] = world.call(method, **args)
    except BridgeError as e:
        out["dry_run"] = {"refused": e.code}
    if len(towns) > 1:
        br, used = build_affordable(world, towns[0]["id"], towns[1]["id"])
        out["build"] = {**dataclasses.asdict(br), "ladder": list(used)}
    rs = world.admin.rcon(f"reseed {seed & 0xFFFFFFFF}")
    out["reseed"] = bool(rs) and rs[0].startswith("Reseeded")
    world.step(days=days, timeout=3600)
    out["checksum_after"] = world.call("checksum")
    out["ticks"] = world.state()["ticks"]
    out["net_worth"], out["money"] = _net_worth(world)
    return out


def pool_mismatches(fresh: dict, pooled: dict) -> list[str]:
    """The observations in which a pooled game differs from a fresh one."""
    return [k for k in sorted(set(fresh) | set(pooled)) if _first_diff(fresh.get(k), pooled.get(k)) is not None]


def measure_pool(saves: list[Path], days: int = 91, seed: int = 1, abuse: bool = True, wp=None, fresh=None,
                 observe=None) -> dict:
    """Per save: observe a game loaded into a fresh server, then the same save loaded through one ``WorldPool``
    (a single server, reused for every save in turn and once more for the first, so each reload follows a
    game that was played, built on and left behind). With ``abuse`` the previous owner hands its World back
    with a step still in flight, the worst a failed job leaves. Every pooled observation must equal its fresh
    one; ``pooled_starts`` is the OpenTTD processes the pooled arm started (1 when reuse works)."""
    from rh17m import pool as P
    from rh17m import tracing

    observe = observe or observe_game
    fresh = fresh or P.fresh_load
    saves = [Path(x) for x in saves]
    with tempfile.TemporaryDirectory(prefix="rh17m-pool-bench-") as tmp:
        tmp = Path(tmp)
        wp = wp or P.WorldPool(World, P.fresh_load, base=tmp / "pool", recycle=10**6)
        try:
            ref: dict[Path, dict] = {}
            for i, save in enumerate(saves):
                w, fresh_s = _timed(fresh, tmp / f"fresh{i}", save)
                try:
                    ref[save] = {**observe(w, days, seed), "_load_s": fresh_s}
                finally:
                    w.close()
            starts0 = tracing.server_starts()
            rows = []
            for i, save in enumerate([*saves, saves[0]]):
                w, pooled_s = _timed(wp.acquire, tmp / f"pooled{i}", save)
                try:
                    got = observe(w, days, seed)
                    if abuse:
                        w.admin.send_gs({"id": 10**9 + i, "m": "step", "a": {"days": 30}})
                finally:
                    wp.release(w)
                want = {k: v for k, v in ref[save].items() if k != "_load_s"}
                bad = pool_mismatches(want, got)
                meta = save.with_suffix(".json")
                veh = json.loads(meta.read_text()).get("vehicles") if meta.exists() else None
                rows.append({"save": save.name, "vehicles": veh, "ok": not bad, "mismatch": bad,
                             "fresh_load_ms": round(1e3 * ref[save]["_load_s"]), "pooled_load_ms": round(1e3 * pooled_s),
                             "fresh": want, "pooled": got})
            pooled_starts = tracing.server_starts() - starts0
        finally:
            wp.shutdown()
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "pooled_starts": pooled_starts, "days": days}


def _rss_mb(pid: int) -> float | None:
    import subprocess

    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], check=False, capture_output=True,
                         text=True).stdout.split()
    return round(int(out[0]) / 1024, 1) if out else None


def _cpu_s(pid: int) -> float | None:
    import subprocess

    out = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], check=False, capture_output=True,
                         text=True).stdout.strip()
    if not out:
        return None
    m, _, s = out.partition(":")
    return 60 * int(m) + float(s)


def measure_pool_soak(save: Path, reloads: int = 200, days: int = 30, seed: int = 1, every: int = 50) -> dict:
    """One pooled server, never recycled, loaded ``reloads`` times with ``days`` of play after each: its RSS
    every ``every`` reloads (does anything leak across loads?), the reload time, whether every replay of the
    same save and seed ends in one game state, and what the server costs idle (CPU seconds per second)."""
    from rh17m import pool as P

    save = Path(save)
    rss, load_ms, checks = [], [], set()
    with tempfile.TemporaryDirectory(prefix="rh17m-soak-") as tmp:
        wp = P.WorldPool(World, P.fresh_load, base=Path(tmp) / "pool", recycle=10**9)
        pid = None
        try:
            for i in range(reloads + 1):
                w, s = _timed(wp.acquire, Path(tmp) / "w", save)
                try:
                    pid = w.server.proc.pid
                    load_ms.append(1e3 * s)
                    if i % every == 0:
                        rss.append((i, _rss_mb(pid)))
                    w.admin.rcon(f"reseed {seed & 0xFFFFFFFF}")
                    w.step(days=days, timeout=3600)
                    checks.add(json.dumps(w.call("checksum"), sort_keys=True))
                finally:
                    wp.release(w)
            if rss[-1][0] != reloads:
                rss.append((reloads, _rss_mb(pid)))
            c0, t0 = _cpu_s(pid), time.perf_counter()
            time.sleep(5)
            c1 = _cpu_s(pid)
            idle = round((c1 - c0) / (time.perf_counter() - t0), 3) if None not in (c0, c1) else None
        finally:
            wp.shutdown()
    return {"reloads": reloads, "rss_mb": rss, "distinct_states": len(checks),
            "first_load_ms": round(load_ms[0]), "reload_ms_median": round(statistics.median(load_ms[1:])),
            "reload_ms_max": round(max(load_ms[1:])), "idle_cpu": idle}


def _pool_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rh17m bench pool", description=measure_pool.__doc__)
    p.add_argument("--saves", nargs="*", type=Path, default=None, help="default: spread over data/states by vehicles")
    p.add_argument("--root", type=Path, default=DATA / "states")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--days", type=int, default=91)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-abuse", action="store_true", help="hand Worlds back clean instead of mid-step")
    p.add_argument("--soak", type=int, default=0, metavar="N", help="also reload one server N times and report its RSS")
    p.add_argument("--soak-save", type=Path, default=DATA / "states" / f"{PINNED_STATE}.sav")
    a = p.parse_args(argv)
    saves = a.saves if a.saves else pick_saves(a.root, a.count)
    missing = [str(x) for x in saves if not Path(x).is_file()]
    if missing or not saves:
        p.error(f"not found: {', '.join(missing) or 'no saves under ' + str(a.root)}")
    r = measure_pool(saves, a.days, a.seed, abuse=not a.no_abuse)
    for row in r["rows"]:
        b = row["fresh"].get("build") or {}
        print(f"{'OK' if row['ok'] else 'MISMATCH':8} {row['save']}  veh={row['vehicles']}  "
              f"load fresh {row['fresh_load_ms']} ms / pooled {row['pooled_load_ms']} ms  "
              f"build ok={b.get('ok')} cost={b.get('cost')}  "
              + ("" if row["ok"] else f"differs: {','.join(row['mismatch'])}"), flush=True)
    print(f"pool: {sum(x['ok'] for x in r['rows'])}/{len(r['rows'])} pooled games identical to fresh ones "
          f"({a.days} d), {r['pooled_starts']} server start(s) in the pooled arm")
    ok = r["ok"] and r["pooled_starts"] == 1
    if a.soak:
        soak = measure_pool_soak(a.soak_save, a.soak)
        print(json.dumps(soak))
        ok = ok and soak["distinct_states"] == 1
    return 0 if ok else 1
