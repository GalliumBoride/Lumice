"""Explore a literal and transfer its shape to solar or lamp analysis."""
import queue
import subprocess
import sys
import tempfile
import threading
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

from path_heights import analyze
from height_bounds import bracket

HERE = Path(__file__).resolve().parent
LABELS = {'H': '中柱高度 H', 'U': '上锥比例 U', 'L': '下锥比例 L', 'z': '入口轴向坐标'}
INK, QUIET, GRID = '#132c37', '#486372', '#dbe7e9'
FILL, LINE, MARK = '#abe5d8', '#08766b', '#bb421e'


def text_range(d):
    if not d:
        return '—'
    if d['status'] == 'degenerate_or_unresolved':
        return '退化或精度不足'
    if d['status'] != 'positive':
        return '无可行区'
    a, b = d['closure']
    return f'{a:.6g}  ~  ' + ('∞' if b is None else f'{b:.6g}')


def graph(canvas, result, key):
    canvas.delete('all')
    w, h = canvas.winfo_width(), canvas.winfo_height()
    if w < 140 or h < 120:
        return
    def text(x, y, value, anchor='center', color=INK, font=('Microsoft YaHei UI', 9)):
        canvas.create_text(x, y, text=value, fill=color, anchor=anchor, font=font)
    text(13, 10, LABELS[key[0]]+'  ×  '+LABELS[key[1]], 'nw', INK, ('Microsoft YaHei UI', 10, 'bold'))
    points = result.get(key + '_section', [])
    if not points:
        why = result.get('status', '')
        msg = '末面无透射' if why == 'no_exit_transmission' else (
            '入射方向与面序不符' if why else '无正面积截面或边界退化')
        text(w/2, h/2, msg, color=QUIET)
        return
    cfg = result['input']
    pyr = cfg.get('pyramid', {})
    position = dict(H=cfg['height'], U=pyr.get('upper_h'), L=pyr.get('lower_h'), z=None)
    x0, x1, y0, y1 = 63, w-32, 49, h-32
    xmin, xmax = 0, result['section_H_max'] if key[0] == 'H' else 1.
    if key[1] == 'z':
        lim = 1.12*max(abs(p[1]) for p in points)
        ymin, ymax = -lim, lim
    else:
        ymin, ymax = 0., 1.
    def X(x):
        return x0+(x-xmin)*(x1-x0)/(xmax-xmin)
    def Y(y):
        return y1-(y-ymin)*(y1-y0)/(ymax-ymin)
    for i in range(5):
        x, y = xmin+i*(xmax-xmin)/4, ymin+i*(ymax-ymin)/4
        canvas.create_line(X(x), y0, X(x), y1, fill=GRID)
        canvas.create_line(x0, Y(y), x1, Y(y), fill=GRID)
        text(X(x), y1+13, f'{x:.3g}', color=QUIET)
        text(x0-7, Y(y), f'{y:.3g}', 'e', QUIET)
    canvas.create_polygon([v for x, y in points for v in (X(x), Y(y))], fill=FILL, outline=LINE, width=2)
    x,y = position[key[0]], position[key[1]]
    if x <= xmax:
        if y is None:
            canvas.create_line(X(x), y0, X(x), y1, fill=MARK, width=2, dash=(4,3))
            interval = result.get('entry_z', {}).get('closure')
            if interval:
                a, b = interval
                canvas.create_line(X(x), Y(a), X(x), Y(b), fill=MARK, width=4)
        else:
            canvas.create_oval(X(x)-4, Y(y)-4, X(x)+4, Y(y)+4, outline='white', fill=MARK, width=1)
    text(x1+13, y1, key[0], color=QUIET)
    text(x0, y0-11, key[1], color=QUIET)


def domain_band(canvas, doc):
    canvas.delete('all')
    info = doc.get('domain')
    if not info:
        canvas.create_text(14, 22, text='点击「全方向高度」求解内外界。固定方向不可达时仍可查找其他入射方向。',
                           fill=QUIET, anchor='w')
        return
    w = canvas.winfo_width()
    def show(ranges):
        return ' ∪ '.join(f'{lo:.7g}–' + ('∞' if hi is None else f'{hi:.7g}')
                          for lo, hi in ranges[:2]) + (' …' if len(ranges)>2 else '') or '空'
    cfg = doc['input']
    label = {'positive':'当前 H 可通光', 'outside':'当前 H 在外界外', 'unresolved':'当前 H 待定'}[info['at_H']]
    text = '方向自由   /   ' + ('解析' if info['method']=='analytic' else f"{info['boxes']} 个方向分区")
    text += f"      {label}      {len(info['direction_seeds'])} 个引导方向"
    if info['numerical_issues']:
        text += '   ·   存在数值警告'
    canvas.create_text(14, 15, text=text, anchor='w', fill=INK, font=('Microsoft YaHei UI', 10, 'bold'))
    if w < 130:
        return
    high = max([cfg['plot_H_max'], 1.08*cfg['height']] +
               [1.05*x for pair in info['outer'] for x in pair if x is not None])
    def x(v):
        return 24 + (w-48)*min(1., v/high)
    canvas.create_rectangle(24, 35, w-24, 51, fill=GRID, outline='')
    for key, color in [('outer','#ecbc62'), ('inner',LINE)]:
        for a, b in info[key]:
            canvas.create_rectangle(x(a),35,x(b if b is not None else high),51,fill=color,outline='')
    canvas.create_line(x(cfg['height']),30,x(cfg['height']),56,fill=MARK,width=2)
    canvas.create_text(14, 70, text='已证实 H   '+show(info['inner'])+'      外界   '+show(info['outer']),
                       fill=LINE,anchor='w')
    canvas.create_text(14, 92, text='待定   '+show(info['unresolved'])+f'      ·      横轴 0–{high:.6g}，端点可为零通光',
                       fill='#84500c',anchor='w')


def window(root):
    cases=json.loads((HERE/'height_cases.json').read_text(encoding='utf-8'))
    root.title('Lumice   /   面序与晶体高度')
    root.geometry('1150x794')
    root.minsize(1040,738)
    root.configure(bg='#eff4f5')
    root.columnconfigure(1,weight=1)
    root.rowconfigure(0,weight=1)
    panel=ttk.Frame(root,padding=(19,15))
    panel.grid(row=0,column=0,sticky='nsew')
    ttk.Label(panel,text='面序与晶体高度',font=('Microsoft YaHei UI',15,'bold')).grid(row=0,columnspan=2,sticky='w')
    presets=ttk.Combobox(panel,width=30,state='readonly',values=[
        ('锥晶   ' if 'pyramid' in c else '柱晶   ')+c['path'] for c in cases])
    presets.grid(row=1,columnspan=2,sticky='ew',pady=(10,14))
    presets.current(0)
    variables={}
    for i,(key,label) in enumerate([('path','字面光路'),('n','相对折射率 n'),('z','入射局部分量 z'),
            ('t','入射局部分量 t'),('height','中柱高度 H'),('plot_H_max','绘图上限 H'),
            ('upper_h','上锥比例 U'),('lower_h','下锥比例 L'),
            ('upper_wedge_angle','上锥楔角 / °'),('lower_wedge_angle','下锥楔角 / °')],2):
        variables[key]=tk.StringVar()
        ttk.Label(panel,text=label).grid(row=i,column=0,sticky='w',pady=3)
        ttk.Entry(panel,textvariable=variables[key],width=17).grid(row=i,column=1,sticky='ew')
    pyramid=tk.BooleanVar()
    ttk.Checkbutton(panel,text='启用锥晶几何',variable=pyramid).grid(row=12,columnspan=2,sticky='w',pady=5)
    ttk.Label(panel,text='3 至 8 面截距比，逗号分隔').grid(row=13,columnspan=2,sticky='w')
    dist=tk.StringVar()
    ttk.Entry(panel,textvariable=dist).grid(row=14,columnspan=2,sticky='ew',pady=(4,9))
    ttk.Label(panel,text='z、t 在入口面的局部切平面内。\nH 以参考外接圆直径为单位。\nU、L 为 0 到 1 的截锥高度比例。\n图形包含区间端点，边界可能零通光。',foreground=QUIET).grid(row=17,columnspan=2,sticky='w',pady=10)
    right=tk.Frame(root,bg='#eff4f5')
    right.grid(row=0,column=1,sticky='nsew',padx=16,pady=16)
    for i in range(2):
        right.columnconfigure(i,weight=1,uniform='cols')
        right.rowconfigure(i+2,weight=1,uniform='rows')
    headline=tk.StringVar()
    detail=tk.StringVar()
    tk.Label(right,textvariable=headline,font=('Microsoft YaHei UI',14,'bold'),bg='#eff4f5',fg=INK,
             anchor='w').grid(row=0,columnspan=2,sticky='ew',pady=(0,5))
    tk.Label(right,textvariable=detail,font=('Microsoft YaHei UI',10),bg='#eff4f5',fg=QUIET,justify='left',
             anchor='w').grid(row=1,columnspan=2,sticky='ew',pady=(0,9))
    tk.Label(right,text='绿色为可行域闭包，橙色为当前取值。每张图固定未显示的形状参数。',fg=QUIET,
             bg='#eff4f5',anchor='w').grid(row=4,columnspan=2,sticky='ew',pady=(10,0))
    charts={k:tk.Canvas(right,width=200,height=150,bg='white',highlightthickness=0) for k in ('Hz','UL','HU','HL')}
    state={}
    band = tk.Canvas(right,width=300,height=110,bg='white',highlightthickness=0)
    band.grid(row=5,columnspan=2,sticky='ew',pady=(8,0))
    band.bind('<Configure>', lambda e: domain_band(band, state))
    def update():
        try:
            cfg={k:(v.get().strip() if k=='path' else float(v.get())) for k,v in variables.items()
                 if k in ('path','n','z','t','height','plot_H_max')}
            cfg['face_distance']=[float(x) for x in dist.get().replace('，',',').split(',')]
            if pyramid.get():
                cfg['pyramid']={k:float(v.get()) for k,v in variables.items() if k not in cfg}
            doc=analyze(cfg)
        except Exception as err:
            messagebox.showerror('参数检查',str(err),parent=root)
            return
        if state.get('input')==cfg and 'domain' in state:
            doc['domain'] = state['domain']
        state.clear()
        state.update(doc)
        domain_band(band, state)
        headline.set(('锥晶' if pyramid.get() else '柱晶')+'   /   '+cfg['path']+'     ·     固定入射方向')
        rows=['中柱 H   '+text_range(doc.get('H'))+'       入口轴向坐标   '+text_range(doc.get('entry_z'))]
        if pyramid.get():
            rows.append('上锥 U   '+text_range(doc.get('U'))+'       下锥 L   '+text_range(doc.get('L')))
        if 'free_H' in doc:
            info=doc['free_H']
            label='方向自由 · 解析' if info['method']=='analytic' else '方向扫描 · 仅已证实的内区间'
            values=[f"{a:.6g} ~ "+('∞' if b is None else f'{b:.6g}') for a,b in info['intervals']]
            rows.append(label+'   '+('  ∪  '.join(values[:2]) or ('无通量' if info['method']=='analytic' else '未检出'))+
                        (' …' if len(values)>2 else ''))
        detail.set('\n'.join(rows))
        for i,(k,canvas) in enumerate(charts.items()):
            canvas.grid_forget()
            if pyramid.get():
                canvas.grid(row=2+i//2,column=i%2,sticky='nsew',padx=3,pady=3)
            elif not i:
                canvas.grid(row=2,column=0,columnspan=2,rowspan=2,sticky='nsew')
            graph(canvas,state,k)
        return cfg

    def solve():
        cfg = update()
        if not cfg:
            return
        try:
            boxes = int(budget.get())
            if not 1 <= boxes <= 4095:
                raise ValueError('方向分区预算应为 1 至 4095。')
        except ValueError as exc:
            messagebox.showerror('分区预算',str(exc),parent=root)
            return
        button.configure(state='disabled', text='计算中…')
        mail = queue.Queue()
        def worker():
            try:
                mail.put(bracket(cfg,boxes))
            except Exception as exc:
                mail.put(exc)
        def poll():
            if mail.empty():
                root.after(75,poll)
                return
            button.configure(state='normal', text='全方向高度')
            answer = mail.get()
            if isinstance(answer, Exception):
                messagebox.showerror('求解中止',str(answer),parent=root)
            elif state.get('input')==cfg:
                state['domain']=answer
                domain_band(band,state)
        threading.Thread(target=worker,daemon=True).start()
        poll()

    def transfer(light):
        cfg = update()
        if not cfg:
            return
        try:
            folder=HERE/'results'
            folder.mkdir(exist_ok=True)
            work=Path(tempfile.mkdtemp(prefix='transfer-',dir=folder))
            if light=='lamp':
                from lamp_flux import from_height
                doc=from_height(cfg)
                doc['camera'].update(full_sky=True, width=2*doc['camera']['height'])
                doc['height_boxes']=int(budget.get())
                doc['populations'][0]['incident_hint']=[cfg['z'],cfg['t']]
                if state.get('domain',{}).get('direction_seeds'):
                    doc['populations'][0]['direction_seeds']=state['domain']['direction_seeds']
                script=HERE/'lamp_lab.py'
                extra=['--gui']
            else:
                doc=cfg
                script=HERE.parent/'path_flux'/'viewer.py'
                extra=[]
            path=work/'scene.json'
            path.write_text(json.dumps(doc,indent=2),encoding='utf-8')
            subprocess.Popen([sys.executable,str(script),str(path),*extra],
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except Exception as exc:
            messagebox.showerror('传送参数失败',str(exc),parent=root)

    def preset(*_):
        c=cases[presets.current()]
        pyramid.set('pyramid' in c)
        defaults=dict(upper_h=.55,lower_h=.45,upper_wedge_angle=28.,lower_wedge_angle=33.)
        for k,v in variables.items():
            v.set(c.get(k,c.get('pyramid',{}).get(k,defaults.get(k))))
        dist.set(', '.join(f'{v:g}' for v in c.get('face_distance',[1]*6)))
        update()
    def save():
        name=filedialog.asksaveasfilename(parent=root,defaultextension='.json',initialfile='height-domain.json')
        if name:
            Path(name).write_text(json.dumps(state,indent=2,allow_nan=False),encoding='utf-8')
    for key,c in charts.items():
        c.bind('<Configure>',lambda e,k=key: graph(charts[k],state,k))
    presets.bind('<<ComboboxSelected>>',preset)
    ttk.Button(panel,text='计算可行域',command=update).grid(row=15,column=0,sticky='ew',pady=3)
    ttk.Button(panel,text='导出计算结果',command=save).grid(row=15,column=1,sticky='ew',padx=(5,0))
    button=ttk.Button(panel,text='全方向高度',command=solve)
    button.grid(row=16,column=0,sticky='ew',pady=3)
    budget=tk.StringVar(value='63')
    ttk.Combobox(panel,textvariable=budget,values=('15','31','63','127','255','511'),width=11).grid(
        row=16,column=1,sticky='ew',padx=(5,0))
    ttk.Button(panel,text='转入发散光',command=lambda:transfer('lamp')).grid(row=18,column=0,sticky='ew')
    ttk.Button(panel,text='点太阳 90%',command=lambda:transfer('sun')).grid(row=18,column=1,sticky='ew',padx=(5,0))
    ttk.Label(panel,text='右侧数字为分区预算。灯光采用 D65，\nn 供几何预分析与点太阳查询使用。',foreground=QUIET).grid(
        row=19,columnspan=2,sticky='w',pady=5)
    root.bind('<Return>',lambda e:update())
    preset()
    return presets,preset,state,charts


if __name__=='__main__':
    root=tk.Tk()
    window(root)
    root.mainloop()
