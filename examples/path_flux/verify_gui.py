"""Smoke-test Tk controls and projections. Optional replay needs a real query JSON."""
import argparse
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from types import SimpleNamespace

import viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.engine:
        viewer.ENGINE = args.engine.resolve()
    if args.replay:
        fixture = json.loads(args.replay.read_text(encoding="utf-8"))
        viewer.query = lambda values, offset: fixture
    errors = []
    messagebox.showerror = lambda title, msg, **kw: errors.append(msg)
    root = tk.Tk()
    root.withdraw()
    root.report_callback_exception = lambda kind, err, tb: errors.append(str(err))
    try:
        case = dict(path="3-5-1-8", height=1., n=1.31)
        v = viewer.Viewer(root, case)
        start = time.monotonic()
        while not v.data and not errors and time.monotonic()-start < 120:
            root.update()
            time.sleep(.02)
        assert not errors and v.data and v.data["path"] == case["path"], errors
        assert all(item["status"] == 0 for item in v.data["results"])
        if v.timer is not None:
            root.after_cancel(v.timer)
        v.canvas.winfo_width = lambda: 1100
        v.canvas.winfo_height = lambda: 510
        for switch in v.layers:
            switch.set(False)
        v.draw()
        references = len(v.canvas.find_all())
        assert not v.line_info
        for i, switch in enumerate(v.layers):
            switch.set(True)
            v.draw()
            assert not errors
            assert (len(v.canvas.find_all()) > references) if i != 6 else (not v.line_info)
            if i < 6:
                idx = next(iter(v.line_info))
                x, y = v.canvas.coords(idx)[:2]
                v.identify(SimpleNamespace(x=x, y=y))
                assert viewer.LAYERS[i][0] in v.hover.get()
            switch.set(False)
        v.wheel(SimpleNamespace(x=512, y=300, num=4, delta=0))
        assert v.zoom > 1
        v.wheel(SimpleNamespace(x=512, y=300, num=5, delta=0))
        assert v.zoom == 1 and v.dx == v.dy == 0
        if v.timer is not None:
            root.after_cancel(v.timer)
        print(sys.platform, tk.TkVersion, "replay" if args.replay else "native query", "8 overlays and hover passed")
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
