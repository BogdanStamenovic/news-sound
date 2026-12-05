"""news-sound: regenerate the broadcast-news sound kit."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ITEMS = ["sfx", "theme", "outro", "stings", "bed"]
DEFAULT_OUT = os.path.expanduser("~/.local/share/morning-brief/sound")
DEFAULT_WORK = os.environ.get("NEWS_SOUND_WORK", "/mnt/windows/news-sound/work")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def cmd_build(a) -> int:
    from .build import Build
    items = a.only.split(",") if a.only else ITEMS
    bad = set(items) - set(ITEMS)
    if bad:
        print(f"news-sound: unknown item(s) {sorted(bad)}; choose from {ITEMS}", file=sys.stderr)
        return 2
    if a.dry_run:
        print(json.dumps({"out": a.out, "work": a.work, "items": items, "candidates_per_item": a.n, "gpu": not a.no_gpu}, indent=2))
        return 0
    b = Build(a.out, a.work, a.n, gpu=not a.no_gpu, log=log)
    for it in items:
        {"sfx": b.sfx_items, "theme": b.theme, "outro": b.outro, "stings": b.stings, "bed": b.bed}[it]()
        b.finish()  # write manifest after every item so a crash keeps finished work
    return 0


def cmd_status(a) -> int:
    p = os.path.join(a.out, "manifest.json")
    if not os.path.exists(p):
        print(f"no kit at {a.out}")
        return 1
    for e in json.load(open(p)):
        l = e.get("loudness", {})
        lu = "n/a" if l.get("lufs_i") is None else f"{l['lufs_i']:.1f}"
        print(f"{e['name']:18} {e['duration_s']:7.2f}s  {lu:>6} LUFS  TP {l.get('true_peak_dbfs', 0):6.2f} dBFS  score {e.get('selection', {}).get('score')}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="news-sound", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate, score and master the kit")
    b.add_argument("--out", default=DEFAULT_OUT)
    b.add_argument("--work", default=DEFAULT_WORK, help="candidate cache (MusicGen raw output is reused)")
    b.add_argument("-n", type=int, default=6, help="base candidate count per item")
    b.add_argument("--only", help=f"comma list of {','.join(ITEMS)}")
    b.add_argument("--no-gpu", action="store_true", help="use cached MusicGen output only")
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(fn=cmd_build)
    s = sub.add_parser("status", help="print the kit manifest summary")
    s.add_argument("--out", default=DEFAULT_OUT)
    s.set_defaults(fn=cmd_status)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
