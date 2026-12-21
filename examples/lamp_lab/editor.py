"""Small Tk front end. All rendering runs through the Lumice CLI on a worker thread."""

import copy
import math
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import webbrowser

from PIL import Image, ImageTk


def edit(args, engine, render, load, save):
    root = tk.Tk()
    root.title("Lumice   /   发散光场景实验")
    root.geometry("1230x800")
    root.minsize(1090, 725)
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    style.configure("TNotebook.Tab", padding=(10, 5))
    style.configure("Heading.TLabel", font=("Microsoft YaHei UI", 12, "bold"))
    root.columnconfigure(1, weight=1)
    root.rowconfigure(1, weight=1)
    header = ttk.Frame(root, padding=(16, 10))
    header.grid(row=0, column=0, columnspan=2, sticky="ew")
    ttk.Label(header, text="发散光   /   场景实验", style="Heading.TLabel").pack(side="left", padx=(0, 20))
    left = ttk.Frame(root, padding=(12, 0, 8, 8))
    left.grid(row=1, column=0, sticky="ns")
    right = ttk.Frame(root, padding=(0, 0, 14, 8))
    right.grid(row=1, column=1, sticky="nsew")
    options = ttk.Notebook(left)
    options.pack(fill="both", expand=True)
    views = ttk.Notebook(right)
    views.pack(fill="both", expand=True)
    canvases = {}
    for key, text in (("plan", "俯视图"), ("total", "合成"), ("direct", "直射"), ("snow", "雪面反射"), ("flux", "Y 90% 边界")):
        canvases[key] = tk.Canvas(views, background="#111c2b", borderwidth=0, highlightthickness=0)
        views.add(canvases[key], text=text)
    details = ttk.Frame(views, padding=12)
    views.add(details, text="光源贡献")
    summary = tk.StringVar(value="点击「高度 + 90%」分析各光源和晶群的贡献。")
    ttk.Label(details, textvariable=summary, wraplength=620).pack(anchor="w", pady=(0, 10))
    table = ttk.Treeview(details, columns=("term", "layer", "share", "captured", "inside", "delta"), show="headings")
    for col, label in zip(table["columns"], ("灯 / 晶群", "类型", "占总 Y", "本项被圈入", "占圈内 Y", "变动 / 总 Y")):
        table.heading(col, text=label)
        table.column(col, width=100, minwidth=65, anchor="center")
    scroll = ttk.Scrollbar(details, orient="vertical", command=table.yview)
    scroll.pack(side="right", fill="y")
    table.configure(yscrollcommand=scroll.set)
    table.pack(fill="both", expand=True)
    status = tk.StringVar(value="观察者在原点。每盏灯、每个晶群和每层光照分开计算。")
    ttk.Label(root, textvariable=status, padding=(14, 6), wraplength=1030).grid(
        row=2, column=0, columnspan=2, sticky="w")
    result, scene, busy = None, load(args.scene), False
    events = queue.Queue()
    where = {"lamps": 0, "populations": 0}
    backend = tk.StringVar(value=args.backend)
    variables = []
    selected = {}
    refresh_id = None

    def redraw():
        nonlocal refresh_id
        refresh_id = None
        if views.index("current") == len(canvases):
            table.delete(*table.get_children())
            if not result or not (result / "flux.json").exists():
                summary.set("点击「高度 + 90%」分析各光源和晶群的贡献。")
                return
            report = load(result / "flux.json")
            scope = "全景 4π" if report["full_sky"] else "画内"
            detail = "圈内指所有分量共用的 90% 区域。" if report["status"] == "checked" else "复查未通过，省略区域统计。"
            summary.set(f"上一次渲染    ·    {scope}线性 Y    ·    合并两次独立复查。{detail}\n末列为本项从 A 到 B 的变化量除以两次总 Y 的均值。破折号表示无定义。")
            for row in report.get("contributions", []):
                kind = "直射" if row["layer"] == "direct" else "雪面反射"
                fractions = ["—" if row[k] is None else f"{row[k]:.3%}" for k in ("share", "captured", "share_inside")]
                change = row.get("delta_total")
                delta = "—" if change is None else f"{change:+.3%}"
                table.insert("", "end", values=(row["name"], kind, *fractions, delta))
            return
        key = list(canvases)[views.index("current")]
        c = canvases[key]
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if min(w, h) < 10:
            return
        if key != "plan":
            if not result or not (result / (key + ".png")).is_file():
                tip = "点击「高度 + 90%」进行四次独立渲染" if key == "flux" else "渲染后在此对照三层结果"
                c.create_text(w/2, h/2, text=tip, fill="#bacbe0")
                return
            with Image.open(result / (key + ".png")) as raw:
                raw.thumbnail((w, h), Image.Resampling.LANCZOS)
                c.photo = ImageTk.PhotoImage(raw)
            c.create_image(w/2, h/2, image=c.photo)
            title = "同一曝光    /    上一次渲染"
            if key == "flux":
                report = load(result / "flux.json")
                scope = "全景 4π" if report.get("full_sky") else "画内"
                msg = scope + " Y    /    复查通过" if report["status"] == "checked" else "复查未通过，未画线"
                title = msg + "    " + "   ".join(f"{x:.2%}" for x in report["checked"])
                if "solid_angle_iou" in report:
                    title += f"    ·    重合 {report['solid_angle_iou']:.1%}"
                if report.get("touches_crop"):
                    title += "    ·    轮廓触及画框"
            c.create_text(14, 14, text=title, fill="#cfe1f5", anchor="nw")
            return
        try:
            doc = read()
        except (ValueError, TypeError):
            return
        lamps = doc["lamps"]
        scale = max(10, max(max(abs(s["x"]), abs(s["y"])) for s in lamps) * 1.6)
        m = min((h - 80) / 1.35, (w - 55) / 2) / scale
        ox, oy = w * .5, h * .72

        def pixel(x, y):
            return ox + y*m, oy - x*m

        def box(data, color, dashed):
            a, b = pixel(data["x_max"], data["y_min"])
            d, e = pixel(data["x_min"], data["y_max"])
            c.create_rectangle(a, b, d, e, outline=color, width=2, dash=dashed)
            return max(24, min(w-50, (a+d)/2)), max(38, min(h-34, (b+e)/2))

        step = 10 ** int(math.floor(math.log10(scale / 3)))
        if step*m < 30:
            step *= 5
        for i in range(-40, 41):
            a, b = pixel(i*step, i*step)
            ink = "#3a536c" if i == 0 else "#203349"
            c.create_line(0, b, w, b, fill=ink)
            c.create_line(a, 0, a, h, fill=ink)
        for i, item in enumerate(doc["populations"]):
            color = ("#6cdbd1", "#bca6ff", "#98c5fe", "#f996bc")[i % 4]
            x, y = box(item, color, ())
            c.create_text(x, y, text=f"晶群 {i+1}\n{item['zenith']:g}° ± {item['tilt']:g}°", fill=color, justify="center")
        if doc["ground"]["enabled"]:
            box(doc["ground"], "#a8b8ce", (5, 5))
        for i, item in enumerate(lamps):
            x, y = pixel(item["x"], item["y"])
            c.create_line(ox, oy, x, y, fill="#736442", dash=(3, 4))
            c.create_oval(x-6, y-6, x+6, y+6, fill="#ffd277", outline="")
            c.create_text(x, y-19, text=f"灯 {i+1}   {item['z']:g} m", fill="#ffdb90")
        c.create_oval(ox-5, oy-5, ox+5, oy+5, fill="white")
        c.create_text(ox, oy+19, text="观察者", fill="white")
        c.create_text(14, 14, text=f"↑ +X     → +Y       每格 {step:g} m       虚线框为雪面采样区",
                      fill="#cfe1f5", anchor="nw")

    def schedule(*_):
        nonlocal refresh_id
        if refresh_id:
            root.after_cancel(refresh_id)
        refresh_id = root.after(100, redraw)

    def read():
        current = copy.deepcopy(scene)
        for target, key, var, kind in variables:
            obj = current
            if target in where:
                obj = current[target][where[target]]
            elif target:
                obj = current[target]
            obj[key] = kind(var.get())
        if current["camera"].get("full_sky"):
            current["camera"]["width"] = current["camera"]["height"] * 2
        return current

    def safely(action):
        try:
            action()
        except Exception as exc:
            messagebox.showerror("检查场景", str(exc), parent=root)

    def switch(name, operation):
        nonlocal scene
        scene = read()
        if operation == "+":
            scene[name].append(copy.deepcopy(scene[name][where[name]]))
            where[name] = len(scene[name]) - 1
        elif operation == "-":
            if len(scene[name]) > 1:
                scene[name].pop(where[name])
                where[name] = max(0, where[name]-1)
        else:
            where[name] = selected[name].current()
        rebuild()

    def shape_dialog():
        nonlocal scene
        scene = read()
        group = scene["populations"][where["populations"]]
        box = tk.Toplevel(root)
        box.title("晶形与面截距")
        box.transient(root)
        frame = ttk.Frame(box, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="3 至 8 面截距比，逗号分隔").grid(row=0, columnspan=2, sticky="w")
        dist = tk.StringVar(value=", ".join(str(x) for x in group.get("face_distance", [1]*6)))
        ttk.Entry(frame, textvariable=dist, width=36).grid(row=1, columnspan=2, sticky="ew", pady=(4, 12))
        enabled = tk.BooleanVar(value=bool(group.get("pyramid")))
        ttk.Checkbutton(frame, text="启用锥晶", variable=enabled).grid(row=2, columnspan=2, sticky="w")
        entries = {}
        for i, (k, label, default) in enumerate([("upper_h", "上锥高度比例", 0.55), ("lower_h", "下锥高度比例", 0.45),
                  ("upper_wedge_angle", "上锥楔角 / °", 28), ("lower_wedge_angle", "下锥楔角 / °", 33)], 3):
            entries[k] = tk.StringVar(value=group.get("pyramid", {}).get(k, default))
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=4)
            ttk.Entry(frame, width=13, textvariable=entries[k]).grid(row=i, column=1)
        ttk.Label(frame, text="晶群页的高径比对应中柱高度 H。\n锥晶与不等截距支持 CPU 和 CUDA。", foreground="#47566d").grid(
            row=7, columnspan=2, sticky="w", pady=10)

        def apply_shape():
            distances = [float(x) for x in dist.get().replace("，", ",").split(",")]
            if len(distances) != 6 or not all(math.isfinite(x) for x in distances):
                raise ValueError("需要 6 个有限的面截距。")
            if enabled.get():
                params = {k: float(v.get()) for k, v in entries.items()}
                for side in ("upper", "lower"):
                    if not 0 <= params[side + "_h"] <= 1 or not .1 <= params[side + "_wedge_angle"] <= 89.9:
                        raise ValueError("高度比例在 0 至 1 之间，楔角在 0.1° 至 89.9° 之间。")
                group["pyramid"] = params
            else:
                group.pop("pyramid", None)
            if distances == [1]*6:
                group.pop("face_distance", None)
            else:
                group["face_distance"] = distances
            box.destroy()
            rebuild()
        ttk.Button(frame, text="应用", command=lambda: safely(apply_shape)).grid(row=8, columnspan=2, sticky="ew")
        box.grab_set()

    def rebuild():
        scene.setdefault("guide_direction", False)
        scene.setdefault("symmetry", "PBD")
        scene["camera"].setdefault("full_sky", False)
        tab_index = options.index("current") if options.tabs() else 0
        for child in options.winfo_children():
            child.destroy()
        variables.clear()
        bounds = [("x_min", "X 下界 / m"), ("x_max", "X 上界 / m"),
                  ("y_min", "Y 下界 / m"), ("y_max", "Y 上界 / m")]
        for target, title, fields in [
            ("lamps", "灯", [("x", "X / m"), ("y", "Y / m"), ("z", "Z / m"), ("radius", "半径 / m"),
                             ("power", "相对功率"), ("spectrum", "光谱预设", str)]),
            ("populations", "晶群", [("height", "高径比"), ("zenith", "轴天顶角 / °"), ("tilt", "倾斜标准差 / °"),
                                     ("density", "相对密度"), *bounds, ("z_min", "Z 下界 / m"), ("z_max", "Z 上界 / m")]),
            ("ground", "雪面", [("enabled", "开启地面及一次反射", bool), ("z", "地面高度 / m"),
                                ("albedo", "反照率 0–1"), *bounds]),
            ("", "渲染", [("path", "光路面序", str), ("symmetry", "对称扩展，空为单条", str),
                          ("integrate_entry", "入射面面积积分", bool),
                          ("guide_direction", "按面积与菲涅耳能量引导方向", bool),
                          ("rays_per_term", "每项光线数", int), ("max_hits", "最大击面数", int),
                          ("seed", "种子，0 为随机", int), ("range", "最大距离 / m", float, "medium"),
                          ("extinction", "消光 / m⁻¹", float, "medium"), ("fov", "视场 / °", float, "camera"),
                          ("azimuth", "方位 / °", float, "camera"), ("elevation", "仰角 / °", float, "camera"),
                          ("width", "宽度 / px", int, "camera"), ("height", "高度 / px", int, "camera"),
                          ("full_sky", "全景 4π，宽为高度两倍，忽略视场", bool, "camera")])]:
            page = ttk.Frame(options, padding=(12, 12))
            options.add(page, text=title)
            if target in where:
                bar = ttk.Frame(page)
                bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
                combo = ttk.Combobox(bar, state="readonly", width=12,
                                     values=[f"{title} {i+1}" for i in range(len(scene[target]))])
                combo.current(where[target])
                selected[target] = combo
                combo.pack(side="left")
                combo.bind("<<ComboboxSelected>>", lambda e, t=target: safely(lambda: switch(t, "")))
                for symbol, label in (("+", "复制"), ("-", "移除")):
                    ttk.Button(bar, text=label, width=6,
                               command=lambda s=symbol, t=target: safely(lambda: switch(t, s))).pack(side="left", padx=4)
            if target == "populations":
                ttk.Button(bar, text="晶形…", width=7, command=lambda: safely(shape_dialog)).pack(side="left", padx=3)
            for row, field in enumerate(fields, 1):
                key, label = field[:2]
                kind = field[2] if len(field) > 2 else float
                part = field[3] if len(field) > 3 else target
                obj = scene[part][where[part]] if part in where else (scene[part] if part else scene)
                v = tk.BooleanVar(value=obj[key]) if kind is bool else tk.StringVar(value=str(obj[key]))
                if kind is bool:
                    ttk.Checkbutton(page, variable=v, text=label).grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
                else:
                    ttk.Label(page, text=label, width=17).grid(row=row, column=0, sticky="w", pady=5)
                    if key == "symmetry":
                        entry = ttk.Combobox(page, textvariable=v, values=["", "PBD", "P", "PB", "PD"], width=15)
                    elif key == "spectrum":
                        entry = ttk.Combobox(page, textvariable=v, values=["D65", "D50", "A"], width=15)
                    else:
                        entry = ttk.Entry(page, textvariable=v, width=17)
                    entry.grid(row=row, column=1, pady=4)
                variables.append((part, key, v, kind))
                v.trace_add("write", schedule)
            tips = {"lamps": "坐标相对眼睛，半径 0 表示点光源。\n光束可在 JSON 里添加 beam。",
                    "populations": "0° 为竖直轴，90° 为水平轴。\n方位角和自转角均匀分布。",
                    "ground": "地面无限延伸，只对框内采样反射。\n反照率为零时仅保留遮挡。",
                    "": "方向引导需要面积积分。锥晶与不等\n截距柱晶支持 CPU 和 CUDA，2–7 面。"}
            ttk.Label(page, text=tips[target], foreground="#47566d").grid(
                row=len(fields)+1, column=0, columnspan=2, pady=12, sticky="w")
        options.select(tab_index)
        schedule()

    def open_scene(file=None):
        nonlocal scene, result
        name = file or filedialog.askopenfilename(filetypes=[("场景", "*.json")], parent=root)
        if name:
            doc = load(name)
            if not all(k in doc for k in ("camera", "medium", "populations", "lamps", "ground")):
                raise ValueError("请打开本工具的场景文件。")
            scene, result = doc, None
            where.update(lamps=0, populations=0)
            views.select(0)
            rebuild()
            status.set(f"已加载   {Path(name).name}")

    def save_as():
        doc = read()
        name = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("场景", "*.json")], parent=root)
        if name:
            save(name, doc)
            status.set(f"已保存   {name}")

    def run(validate=False):
        nonlocal busy
        if busy:
            return
        doc, device = read(), backend.get()
        busy = True
        button.configure(state="disabled")
        for ctl in header.winfo_children():
            if isinstance(ctl, ttk.Button):
                ctl.configure(state="disabled")

        def worker():
            try:
                def notify(msg):
                    events.put(("progress", msg))
                boxes = int(doc.get("height_boxes", 31))
                if not 1 <= boxes <= 4095:
                    raise ValueError("方向分区预算应为 1 至 4095。")
                if validate:
                    from lamp_flux import check_scene
                    path = check_scene(doc, engine, args.output, device, notify, boxes)
                else:
                    domains = []
                    if doc.get("guide_direction"):
                        from lamp_flux import prepare
                        prepared, domains = prepare(doc, boxes, notify)
                    else:
                        prepared = doc
                    path = render(prepared, engine, args.output, device, notify)
                    if domains:
                        save(path / "domains.json", domains)
                events.put(("ok", path))
            except Exception as exc:
                events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=False).start()

    def poll():
        nonlocal busy, result
        while not events.empty():
            kind, data = events.get()
            if kind == "progress":
                status.set("渲染中    " + data)
                continue
            busy = False
            for ctl in header.winfo_children():
                if isinstance(ctl, ttk.Button):
                    ctl.configure(state="normal")
            if kind == "ok":
                result = data
                checked = (data / "flux.json").is_file()
                views.select(4 if checked else 1)
                schedule()
                if checked:
                    report = load(data / "flux.json")
                    scope = "全景 4π" if report.get("full_sky") else "画面内"
                    detail = {"checked": f"青线为{scope}约 90% 的线性 Y", "empty": "至少一帧没有可用光",
                              "duplicate_frames": "复查帧重复", "unstable": "复查不稳定，可提高光线数"}[report["status"]]
                    bound = report.get("axis_requirement", {}).get("min_axis_shift_deg", 0.)
                    if bound > 0:
                        detail += f"    ·    几何要求晶轴偏离中心至少 {bound:.4g}°"
                    status.set(f"{detail}    ·    引导方向数 {report['seed_counts']}    ·    {data.name}")
                else:
                    status.set(f"结果已保存    {data.name}    ·    切换标签可比较相同曝光下的直射与反射。")
            else:
                status.set("渲染失败")
                messagebox.showerror("Lumice", data, parent=root)
        root.after(150, poll)

    def folder():
        target = (result or args.output).resolve()
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(target)
        else:
            webbrowser.open(target.as_uri())

    here = Path(__file__).resolve().parent
    for label, callback in [("双灯示例", lambda: open_scene(here / "scene.json")),
                            ("3-1-5-8-2", lambda: open_scene(here / "guided31582.json")),
                            ("锥晶示例", lambda: open_scene(here / "pyramid1352.json")),
                            ("打开", open_scene), ("另存为", save_as), ("结果目录", folder)]:
        ttk.Button(header, text=label, width=10, command=lambda f=callback: safely(f)).pack(side="left", padx=2)
    button = ttk.Button(header, text="开始渲染", command=lambda: safely(run))
    button.pack(side="right", padx=(6, 0))
    ttk.Button(header, text="高度 + 90%", command=lambda: safely(lambda: run(True))).pack(side="right", padx=4)
    ttk.Combobox(header, textvariable=backend, state="readonly", values=["auto", "cuda", "cpu", "metal"],
                 width=8).pack(side="right")
    views.bind("<<NotebookTabChanged>>", schedule)
    views.bind("<Configure>", schedule)
    rebuild()
    poll()
    root.mainloop()
