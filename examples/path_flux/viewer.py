"""Compare two axis spreads for prism or pyramidal crystals with the Analyze API."""
import sys
from functools import lru_cache
import json
import math
from pathlib import Path
import queue
import re
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
def find_query():
    name = "FluxQuery.exe" if sys.platform == "win32" else "FluxQuery"
    for directory in (HERE, HERE.parent.parent / "build/Release/static/bin", HERE.parent.parent):
        if (directory/name).is_file():
            return directory/name
    return HERE/name


ENGINE = find_query()
LABELS = ["已复查", "固定轴没有连续三维取向密度", "点像没有二维轮廓",
          "未检出可用功率，可能极弱或不可达", "估计不稳定，暂不显示轮廓", "已取消"]
BG, INK, FAINT, CYAN = "#0d1720", "#eff6fa", "#a4bac8", "#6ae3e7"


LAYERS = [("几何边界", "#ffcb76"), ("全反射", "#c199ff"), ("入射掠射", "#65a3ff"),
          ("出射掠射", "#ff858a"), ("内部掠射", "#c6e363"), ("焦散", "#ffc1ee"),
          ("竖直轴轨迹", "#eeeeee"), ("功率 90%", CYAN)]
OFFSETS = ["−1σ", "中心", "+1σ"]


@lru_cache(maxsize=16)
def invoke(*params):
    item = subprocess.run([str(ENGINE), *params], capture_output=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                          timeout=60 if params[-1] == "--lines" else None)
    if item.returncode:
        raise ValueError(item.stderr.decode(errors="replace").strip() or "计算失败")
    return json.loads(item.stdout)


def query(values, offset=0):
    word, alt, zenith, narrow, wide, height, index = values[:7]
    spec = values[7:] or ['1,1,1,1,1,1', '']
    def split(text):
        return [x for x in re.split(r"[,，\s]+", text.strip()) if x]
    distances, pyramid = map(split, spec)
    if len(distances) != 6 or len(pyramid) not in (0, 4):
        raise ValueError("需要 6 个截距比。锥晶需另填 U、L、上楔角、下楔角。")
    if not re.fullmatch(r"(?:[12]?[1-8])(?:-[12]?[1-8]){0,63}", word):
        raise ValueError("请用短横线连接面号。")
    for text, low, high in zip(values[1:], [-90, 0, 0, 0, .00001, 1.000001], [90, 180, 180, 180, 1e5, 5]):
        if not low <= float(text) <= high:
            raise ValueError(f"参数 {text} 应在 {low} 到 {high} 之间。")
    results, cuts, slices = [], {}, []
    for sigma in [narrow, wide]:
        args = (word, alt, zenith, sigma, height, index, *distances, *pyramid)
        results.append(invoke(*args))
        angle = float(zenith) + offset*float(sigma)
        # With full azimuth and roll, crossing a pole reflects colatitude.
        degrees = abs(math.remainder(angle, 360.))
        key = format(degrees, '.12g')
        slices.append(key)
        if key not in cuts:
            try:
                cuts[key] = invoke(word, alt, key, "0", *args[4:], "--lines")
            except (ValueError, subprocess.TimeoutExpired) as exc:
                cuts[key] = dict(zenith=degrees, layers=[], error=str(exc))
    return dict(path=word, altitude=alt, axis_zenith=zenith, height=height, refractive_index=index,
                sigma=[narrow, wide], draws_per_set=131072, sequence=17, results=results,
                boundary_sets=cuts, slice_keys=slices, offset=offset,
                face_distance=list(map(float, distances)), pyramid=list(map(float, pyramid)))


def project(d, side):
    # Equal-area discs centered on +/- Z. Mesh edges end at the equator.
    x, y, z = d
    r = math.sqrt(1 + abs(z))
    return side * y / r, -x / r


def pieces(nodes):
    """Split every equator crossing before projection, preserving arc breaks."""
    if not nodes:
        return
    part = []
    side = 1 if nodes[0][2] >= 0 else -1
    for a, b in zip(nodes, nodes[1:]):
        if not part:
            part.append(a)
        next_side = side if b[2] == 0 else (1 if b[2] > 0 else -1)
        if side != next_side:
            t = a[2]/(a[2] - b[2])
            x, y = (a[j] + t*(b[j]-a[j]) for j in (0, 1))
            length = math.hypot(x, y)
            if length > 1.e-12:
                rim = (x/length, y/length, 0.)
                part.append(rim)
                yield side, part
                part = [rim]
            else:
                yield side, part
                part = []
            side = next_side
        part.append(b)
    yield side, part or nodes[:1]


class Viewer:
    def __init__(self, win, case=None):
        self.win = win
        win.title("Lumice  ·  Path Flux 90%")
        win.configure(bg=BG)
        win.geometry("1200x825")
        win.minsize(1020, 650)
        self.data = None
        self.mail = queue.Queue()
        self.zoom, self.dx, self.dy = 1, 0, 0
        self.timer = None
        top = tk.Frame(win, bg=BG)
        top.pack(fill="x", padx=20, pady=(15, 4))
        tk.Label(top, text="光路功率轮廓", bg=BG, fg=INK, font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        tk.Label(top, text="    柱晶及锥晶  /  点太阳  /  单面序  /  方位与自转均匀", bg=BG, fg=FAINT).pack(side="left")
        ttk.Button(top, text="复位视图", command=self.reset).pack(side="right")
        self.save = ttk.Button(top, text="导出数据", command=self.export, state="disabled")
        self.save.pack(side="right", padx=8)
        entry = tk.Frame(win, bg=BG)
        entry.pack(fill="x", padx=16, pady=8)
        self.inputs = []
        for i, (label, default) in enumerate(zip(
                ["光路面序", "太阳高度 °", "轴天顶角 °", "标准差 A °", "标准差 B °", "高径比", "折射率"],
                ["3-4-5-1", "5", "90", "0.01", "12", "1", "1.31"])):
            entry.columnconfigure(i, weight=2 if i == 0 else 1)
            tk.Label(entry, text=label, anchor="w", bg=BG, fg=FAINT).grid(row=0, column=i, sticky="ew", padx=4)
            val = tk.StringVar(value=default)
            self.inputs.append(val)
            if i == 0:
                box = ttk.Combobox(entry, textvariable=val, values=("3-5-1-8", "4-1-2", "3-4-5-1", "3-1-5-8-2", "3-5"), width=15)
            else:
                box = ttk.Entry(entry, textvariable=val, width=9)
            box.grid(row=1, column=i, padx=4, sticky="ew")
        detail = tk.Frame(win, bg=BG)
        detail.pack(fill="x", padx=16, pady=(0, 5))
        for label, default in [("3–8 面截距比", "1, 1, 1, 1, 1, 1"), ("锥晶 U, L, 上楔角°, 下楔角°  ·  柱晶留空", "")]:
            tk.Label(detail, text=label, bg=BG, fg=FAINT).pack(side="left", padx=4)
            val = tk.StringVar(value=default)
            self.inputs.append(val)
            ttk.Entry(detail, textvariable=val, width=22).pack(side="left", fill="x", expand=True, padx=4)
        if case:
            self.inputs[0].set(case["path"])
            self.inputs[5].set(case["height"])
            self.inputs[6].set(case.get("n", 1.31))
            self.inputs[7].set(", ".join(map(str, case.get("face_distance", [1]*6))))
            if "pyramid" in case:
                keys = ("upper_h", "lower_h", "upper_wedge_angle", "lower_wedge_angle")
                self.inputs[8].set(", ".join(str(case["pyramid"][k]) for k in keys))
        self.go = ttk.Button(entry, text="计算", command=self.start)
        self.go.grid(row=1, column=7, padx=4, sticky="ew")
        layers = tk.Frame(win, bg=BG)
        layers.pack(fill="x", padx=18, pady=4)
        self.layers = []
        for i, (label, color) in enumerate(LAYERS):
            switch = tk.BooleanVar(value=i in (0, 1, 5, 6, 7))
            self.layers.append(switch)
            tk.Checkbutton(layers, text=label, variable=switch, command=self.request, selectcolor=BG,
                           bg=BG, fg=color, activebackground=BG, activeforeground=color,
                           highlightthickness=0, padx=3).pack(side="left")
        self.offset = ttk.Combobox(layers, width=7, values=OFFSETS, state="readonly")
        self.offset.current(1)
        self.offset.pack(side="right", padx=5)
        self.offset.bind("<<ComboboxSelected>>", self.start)
        tk.Label(layers, text="几何切片", bg=BG, fg=FAINT).pack(side="right")
        self.hover = tk.StringVar()
        self.line_info = {}
        self.status = tk.Label(win, text="", anchor="w", bg=BG, fg=CYAN)
        self.status.pack(fill="x", padx=20, pady=4)
        self.canvas = tk.Canvas(win, background="#050e16", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=20, pady=4)
        self.canvas.bind("<Configure>", self.request)
        self.canvas.bind("<Motion>", self.identify)
        tk.Label(win, textvariable=self.hover, font=("Microsoft YaHei UI", 9), anchor="w", bg=BG,
                 fg="#ffcb76").pack(fill="x", padx=20)
        self.canvas.bind("<MouseWheel>", self.wheel)
        if win.tk.call("tk", "windowingsystem") == "x11":
            self.canvas.bind("<Button-4>", self.wheel)
            self.canvas.bind("<Button-5>", self.wheel)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<Double-Button-1>", self.reset)
        tk.Label(win, text="轴天顶角 90° 为水平，0° 为竖直。左右为上、下半球，同心圈每隔 30°。滚轮放大，拖动平移，双击复位。"
                 "\n青线按完整取向分布计算。其余线只描述所选天顶角切片，掠射参考线未限制面内通光。悬停查看面号和光路步序。",
                 justify="left", anchor="w", bg=BG, fg=FAINT).pack(fill="x", padx=20, pady=(4, 14))
        win.bind("<Return>", self.start)
        win.after(60, self.start)

    def start(self, event=None):
        if self.go.instate(["disabled"]):
            return
        vals = [v.get().strip() for v in self.inputs]
        offset = self.offset.current()-1
        self.offset.configure(state="disabled")
        self.hover.set("")
        self.go.configure(state="disabled")
        self.save.configure(state="disabled")
        self.data = None
        self.canvas.delete("all")
        self.status.configure(text=f"正在计算 {vals[0]}，两组标准差各用三批独立取向样本…")

        def worker():
            try:
                self.mail.put(query(vals, offset))
            except Exception as exc:
                self.mail.put(str(exc))

        threading.Thread(target=worker, daemon=True).start()
        self.win.after(60, self.poll)

    def poll(self):
        try:
            result = self.mail.get_nowait()
        except queue.Empty:
            self.win.after(60, self.poll)
            return
        self.go.configure(state="normal")
        self.offset.configure(state="readonly")
        if isinstance(result, str):
            self.status.configure(text="请检查输入")
            messagebox.showerror("无法计算", result, parent=self.win)
            return
        self.data = result
        self.save.configure(state="normal")
        items = [v for cut in result["boundary_sets"].values() for v in cut["layers"]]
        partial = sum(v["status"] != 0 for v in items)
        details = f'采样追踪，未决单元或奇点 {sum(v["unresolved"] for v in items)}'
        if any("error" in cut for cut in result["boundary_sets"].values()):
            details += "    部分切片失败，已保留功率结果"
        if any(v["type"] == "collapsed" for v in items):
            details += "    切片成像降维，无常规二维焦散"
        if partial:
            details += f"    {partial} 组未完整追踪"
        self.status.configure(text="{path}     太阳高度 {altitude}°     轴天顶角 {axis_zenith}°     中柱 H {height}     n = {refractive_index}     ".format(**result)+details)
        self.reset()

    def reset(self, event=None):
        self.zoom, self.dx, self.dy = 1, 0, 0
        self.request()

    def request(self, event=None):
        if self.timer is None:
            self.timer = self.win.after(12, self.draw)

    def wheel(self, event):
        x, y = event.x-self.canvas.winfo_width()/2, event.y-self.canvas.winfo_height()/2
        up = event.num == 4 or (event.num != 5 and event.delta > 0)
        z = max(1, min(120, self.zoom * (1.25 if up else .8)))
        self.dx = x - (x-self.dx)*z/self.zoom
        self.dy = y - (y-self.dy)*z/self.zoom
        self.zoom = z
        if z == 1:
            self.dx = self.dy = 0
        self.request()

    def begin(self, event):
        self.ref = (self.dx-event.x, self.dy-event.y)

    def drag(self, event):
        if self.zoom > 1 and hasattr(self, "ref"):
            self.dx, self.dy = self.ref[0]+event.x, self.ref[1]+event.y
            self.request()

    def identify(self, event):
        labels = [self.line_info[i] for i in self.canvas.find_overlapping(
            event.x-4, event.y-4, event.x+4, event.y+4) if i in self.line_info]
        self.hover.set("     /     ".join(list(dict.fromkeys(labels))[:3]))

    def draw(self):
        self.timer = None
        c, doc = self.canvas, self.data
        self.line_info.clear()
        c.delete("all")
        if not doc:
            return
        w, h = c.winfo_width(), c.winfo_height()
        if w <= 64 or h <= 96:
            return
        radius = self.zoom * min(w/4-16, h/4-24)
        for row, (sigma, v) in enumerate(zip(doc["sigma"], doc["results"])):
            y = h/2+self.dy+(row-.5)*h/2*self.zoom+12*self.zoom
            if y+radius < 0 or y-radius > h:
                continue
            cut = doc["boundary_sets"][doc["slice_keys"][row]]
            arcs = [arc for result in cut["layers"] for arc in result["arcs"] if self.layers[arc["kind"]].get()]
            for side in [1, -1]:
                x = w/2+self.dx-side*radius*1.06
                for angle in (30, 60, 90):
                    r = radius * math.sqrt(1-math.cos(math.radians(angle)))
                    c.create_oval(x-r,y-r,x+r,y+r,outline="#334b59" if angle == 90 else "#192e3e")
                c.create_line(x-radius,y,x+radius,y,fill="#192e3e")
                c.create_line(x,y-radius,x,y+radius,fill="#192e3e")
                for arc in arcs:
                    label, color = LAYERS[arc["kind"]]
                    if arc["step"] >= 0:
                        label += f'   第 {arc["step"]+1} 面，面号 {arc["face"]}'
                    label += f'   分支 {arc["branch"]}，切片 {cut["zenith"]:g}°'
                    for chart, part in pieces(arc["sky"]):
                        if chart != side:
                            continue
                        pts = []
                        for vec in part:
                            ax, ay = project(vec, side)
                            px, py = x+radius*ax, y+radius*ay
                            if not pts or (px-pts[-2])**2+(py-pts[-1])**2 >= .08 or vec is part[-1]:
                                pts.extend((px, py))
                        if arc.get("point") or len(pts) == 2:
                            px, py = pts[:2]
                            idx = c.create_oval(px-2,py-2,px+2,py+2,fill=color,outline="")
                        else:
                            dash = (4,3) if arc["kind"] in (2,3,4) else ()
                            idx = c.create_line(*pts, fill=color, width=1.5, dash=dash, capstyle=tk.ROUND)
                        self.line_info[idx] = label
                for a, b in (v["edges"] if self.layers[7].get() else ()):
                    if (a[2]+b[2])*side < 0:
                        continue
                    ax, ay = project(a, side)
                    bx, by = project(b, side)
                    c.create_line(x+radius*ax, y+radius*ay, x+radius*bx, y+radius*by,
                                  fill=CYAN, width=1.8, capstyle=tk.ROUND)
            text = LABELS[v["status"]]
            if v["status"] == 0:
                text = f'复查 {100*v["check"]:.2f}%    功率 {v["power"][2]:.5g}    有效样本量 {v["effective"][2]:,.0f}'
            c.create_text(w/2+self.dx, y-radius-15, text=f"σ = {sigma}°    切片 {cut['zenith']:g}°    {text}", fill=INK)
        if self.zoom > 1:
            c.create_text(14, 12, text=f"{self.zoom:.1f} ×   A  {doc['sigma'][0]}°   B  {doc['sigma'][1]}°",
                          fill=FAINT, anchor="nw")

    def export(self):
        if self.data:
            name = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
            if name:
                Path(name).write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    root = tk.Tk()
    source = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig')) if len(sys.argv) > 1 else {}
    Viewer(root, source.get("input", source))
    root.mainloop()
