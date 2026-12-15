"""Portable desktop demonstration; the frozen detector and threshold are never tuned here."""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path


def bundle_root():
    if getattr(sys,"frozen",False):
        return Path(sys.executable).resolve().parent.parent
    here=Path(__file__).resolve().parent
    if here.name=="src":
        return here.parent
    updated=here/"delivery/HERIDAL_Demo_v2"
    return updated if updated.exists() else here/"delivery/HERIDAL_Demo"


def load_manifest(root):
    return json.loads((root/"demo_manifest.json").read_text(encoding="utf-8"))


def calculate(root,path,device="auto",cached=False,detectors=None):
    from cvlib import as_np,draw
    manifest=load_manifest(root)
    recorded=json.loads((root/"recorded_predictions.json").read_text(encoding="utf-8"))
    if cached:
        from experiment import sha256
        row=next((r for r in manifest["images"] if r["name"]==path.name),None)
        if row is None or sha256(path)!=row["sha256"]:
            raise ValueError("Для внешнего или изменённого снимка нужен живой расчёт")
        detections=recorded[path.stem]["detections"]
        elapsed=recorded[path.stem]["time_ms"]
        backend="сохранённый прогон (не живой расчёт)"
    else:
        import torch
        from person_detector import PackageDetector
        torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
        actual="0" if device=="cuda" or (device=="auto" and torch.cuda.is_available()) else "cpu"
        if actual=="0" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна. Выберите CPU или Авто")
        detectors={} if detectors is None else detectors
        if actual not in detectors:
            detectors[actual]=PackageDetector(root/"experiment/detector_package.json",device=actual)
        detections,elapsed=detectors[actual](as_np(path))
        backend="CUDA / "+torch.cuda.get_device_name(0) if actual=="0" else "CPU (живой расчёт)"
    original=as_np(path)
    return original,draw(original,detections),detections,elapsed,backend


def export_pair(path,original,annotated,name,count):
    from PIL import Image,ImageDraw
    left=Image.fromarray(original[:,:,::-1])
    right=Image.fromarray(annotated[:,:,::-1])
    output=Image.new("RGB",(left.width*2,left.height+48),"white")
    output.paste(left,(0,48)); output.paste(right,(left.width,48))
    ImageDraw.Draw(output).text((12,12),f"Original | {name} | detections: {count} | frozen HERIDAL detector",fill="black")
    output.save(path)


class Demo:
    def __init__(self,window,root):
        import tkinter as tk
        from tkinter import ttk
        self.tk,self.ttk,self.window,self.root=tk,ttk,window,root
        self.manifest=load_manifest(root)
        package=json.loads((root/"experiment/detector_package.json").read_text(encoding="utf-8"))
        self.confidence=package["confidence"]
        test=json.loads((root/"results/metrics.json").read_text(encoding="utf-8"))
        point=test["at_work_conf"]
        self.metrics_text=(f"Полный test: AP50 {test['ap50']:.3f} · Precision {point['precision']:.3f} · "
                           f"Recall {point['recall']:.3f} · {test['status']}. "
                           "Красные рамки — предсказания; пропуски возможны.")
        self.names=[r["name"] for r in self.manifest["images"]]
        self.events=queue.Queue(); self.detectors={}; self.pictures=None; self.detections=[]
        self.scale=1.; self.cx=self.cy=0.; self.drag=None; self.focus_index=-1
        window.title("HERIDAL — обнаружение человека на аэроснимке")
        window.geometry("1360x850"); window.minsize(1000,650)
        top=ttk.Frame(window,padding=10); top.pack(fill="x")
        self.file=tk.StringVar(value=self.manifest["recommended"][0])
        self.selector=ttk.Combobox(top,textvariable=self.file,values=self.names,state="readonly",width=30)
        self.selector.pack(side="left",padx=4); self.selector.bind("<<ComboboxSelected>>",lambda e:self.preview())
        self.open_button=ttk.Button(top,text="Открыть свой снимок…",command=self.open_file)
        self.open_button.pack(side="left",padx=4)
        self.device=tk.StringVar(value="auto")
        ttk.Combobox(top,textvariable=self.device,values=["auto","cpu","cuda"],state="readonly",width=8).pack(side="left",padx=4)
        self.cached=tk.BooleanVar(value=False)
        ttk.Checkbutton(top,text="Сохранённый результат",variable=self.cached).pack(side="left",padx=6)
        self.run_button=ttk.Button(top,text="Распознать",command=self.run); self.run_button.pack(side="left",padx=4)
        controls=ttk.Frame(window,padding=(10,0)); controls.pack(fill="x")
        for label,command in [("Уместить",self.fit),("+",lambda:self.zoom(1.4)),("−",lambda:self.zoom(1/1.4)),
                              ("К следующему обнаружению",self.focus_detection),("Сохранить PNG…",self.save)]:
            button=ttk.Button(controls,text=label,command=command); button.pack(side="left",padx=4)
            if label.startswith("Сохранить"):
                self.save_button=button; button.state(["disabled"])
        ttk.Label(controls,text="Колесо — масштаб; перетаскивание — перемещение").pack(side="left",padx=10)
        content=ttk.Frame(window,padding=10); content.pack(fill="both",expand=True)
        self.canvases=[]
        for index,title in enumerate(("Исходное изображение","Результат детектора")):
            frame=ttk.LabelFrame(content,text=title); frame.grid(row=0,column=index,sticky="nsew",padx=4)
            canvas=tk.Canvas(frame,background="#20252c",highlightthickness=0); canvas.pack(fill="both",expand=True)
            canvas.bind("<Configure>",lambda e:self.paint())
            canvas.bind("<MouseWheel>",lambda e:self.zoom(1.25 if e.delta>0 else .8,e))
            canvas.bind("<Button-4>",lambda e:self.zoom(1.25,e)); canvas.bind("<Button-5>",lambda e:self.zoom(.8,e))
            canvas.bind("<ButtonPress-1>",lambda e:setattr(self,"drag",(e.x,e.y)))
            canvas.bind("<B1-Motion>",self.pan)
            self.canvases.append(canvas)
        content.rowconfigure(0,weight=1); content.columnconfigure(0,weight=1); content.columnconfigure(1,weight=1)
        self.status=tk.StringVar(value="Выберите снимок и нажмите «Распознать». Первый запуск загружает модель.")
        ttk.Label(window,textvariable=self.status,padding=8,wraplength=1250).pack(fill="x")
        ttk.Label(window,text=self.metrics_text,padding=(10,0,10,10),wraplength=1250).pack(fill="x")
        self.path=root/"images"/self.file.get()
        self.preview(); window.after(100,self.poll)

    def set_pictures(self,original,annotated):
        from PIL import Image
        self.arrays=(original,annotated)
        self.pictures=[Image.fromarray(a[:,:,::-1]) for a in self.arrays]
        self.window.after(50,self.fit)

    def preview(self):
        from cvlib import as_np
        self.path=self.root/"images"/self.file.get()
        self.save_button.state(["disabled"])
        original=as_np(self.path); self.detections=[]
        self.set_pictures(original,original)
        self.status.set(f"{self.path.name}: расчёт ещё не выполнен")

    def open_file(self):
        from tkinter import filedialog,messagebox
        path=filedialog.askopenfilename(initialdir=self.root/"images",filetypes=[("Изображения","*.jpg *.jpeg *.png *.bmp"),("Все файлы","*.*")])
        if path:
            try:
                from cvlib import as_np
                self.path=Path(path); self.file.set(self.path.name); self.detections=[]
                self.save_button.state(["disabled"])
                original=as_np(self.path); self.set_pictures(original,original)
                self.status.set("Внешний снимок: итоговые test-метрики к нему не относятся")
            except Exception as e: messagebox.showerror("Ошибка",str(e))

    def fit(self):
        if self.pictures:
            w,h=self.pictures[0].size
            self.scale=min(max(1,self.canvases[0].winfo_width())/w,max(1,self.canvases[0].winfo_height())/h)
            self.cx,self.cy=w/2,h/2; self.paint()

    def zoom(self,factor,event=None):
        old=self.scale; self.scale=max(.02,min(12,self.scale*factor))
        if event is not None:
            dx=event.x-event.widget.winfo_width()/2; dy=event.y-event.widget.winfo_height()/2
            self.cx+=dx/old-dx/self.scale; self.cy+=dy/old-dy/self.scale
        self.paint()

    def pan(self,event):
        if self.drag:
            self.cx-=(event.x-self.drag[0])/self.scale; self.cy-=(event.y-self.drag[1])/self.scale
            self.drag=(event.x,event.y); self.paint()

    def paint(self):
        if not self.pictures: return
        from PIL import Image,ImageTk
        self.tk_images=[]
        for canvas,picture in zip(self.canvases,self.pictures):
            w,h=max(1,canvas.winfo_width()),max(1,canvas.winfo_height())
            region=(self.cx-w/(2*self.scale),self.cy-h/(2*self.scale),self.cx+w/(2*self.scale),self.cy+h/(2*self.scale))
            viewport=picture.transform((w,h),Image.Transform.EXTENT,region,Image.Resampling.BILINEAR)
            rendered=ImageTk.PhotoImage(viewport); self.tk_images.append(rendered)
            canvas.delete("all"); canvas.create_image(0,0,image=rendered,anchor="nw")

    def focus_detection(self):
        if not self.detections: return
        self.focus_index=(self.focus_index+1)%len(self.detections)
        x1,y1,x2,y2=self.detections[self.focus_index]["bbox"]
        self.cx,self.cy=(x1+x2)/2,(y1+y2)/2
        self.scale=min(self.canvases[0].winfo_width()/max(240,(x2-x1)*5),self.canvases[0].winfo_height()/max(240,(y2-y1)*5))
        self.paint()

    def run(self):
        self.run_button.state(["disabled"]); self.selector.state(["disabled"])
        self.open_button.state(["disabled"]); self.save_button.state(["disabled"])
        self.status.set("Выполняется распознавание… Первое обращение к модели может занять время.")
        path,device,cached=self.path,self.device.get(),self.cached.get()
        def work():
            try: self.events.put(("ok",calculate(self.root,path,device,cached,self.detectors),path))
            except Exception as e:
                import traceback
                (self.root/"outputs").mkdir(exist_ok=True)
                (self.root/"outputs/error.log").write_text(traceback.format_exc(),encoding="utf-8")
                self.events.put(("error",str(e),path))
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        from tkinter import messagebox
        try:
            kind,data,path=self.events.get_nowait()
            self.run_button.state(["!disabled"]); self.selector.state(["!disabled"])
            self.open_button.state(["!disabled"])
            if kind=="error":
                self.status.set("Расчёт не выполнен. Можно выбрать CPU или сохранённый результат.")
                messagebox.showerror("Ошибка распознавания",data)
            else:
                original,annotated,self.detections,ms,backend=data
                self.path=path; self.focus_index=-1; self.set_pictures(original,annotated)
                self.save_button.state(["!disabled"])
                self.status.set(f"{path.name} · Найдено: {len(self.detections)} · {backend} · {ms/1000:.2f} с (без загрузки модели) · confidence={self.confidence:.6f}")
        except queue.Empty: pass
        self.window.after(100,self.poll)

    def save(self):
        from tkinter import filedialog
        path=filedialog.asksaveasfilename(initialdir=self.root/"outputs",initialfile=self.path.stem+"_result.png",defaultextension=".png",filetypes=[("PNG","*.png")])
        if path and self.pictures:
            export_pair(path,*self.arrays,self.path.name,len(self.detections))
            self.status.set(f"Сохранено: {path}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,default=bundle_root())
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--cached",action="store_true")
    p.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    p.add_argument("--gui-smoke",action="store_true")
    a=p.parse_args(); root=a.bundle.resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR",str(root/"outputs/config"))
    os.environ.setdefault("MPLCONFIGDIR",str(root/"outputs/matplotlib"))
    (root/"outputs").mkdir(exist_ok=True)
    if a.self_test:
        name=load_manifest(root)["recommended"][0]
        original,annotated,dets,ms,backend=calculate(root,root/"images"/name,a.device,a.cached)
        export_pair(root/"outputs/self_test.png",original,annotated,name,len(dets))
        (root/"outputs/self_test.json").write_text(json.dumps(dict(image=name,detections=dets,time_ms=ms,backend=backend),ensure_ascii=False,indent=2),encoding="utf-8")
        return
    import tkinter as tk
    window=tk.Tk(); demo=Demo(window,root)
    smoke={}
    if a.gui_smoke:
        def verify_window():
            try:
                expected=json.loads((root/"recorded_predictions.json").read_text())[demo.path.stem]["detections"]
                assert demo.detections==expected
                assert f"confidence={demo.confidence:.6f}" in demo.status.get()
                demo.focus_detection(); demo.zoom(1.2); demo.fit()
                window.update_idletasks()
                smoke.update(passed=True,detections=len(demo.detections),
                             metrics_text=demo.metrics_text,status=demo.status.get())
            except Exception as error:
                smoke.update(passed=False,error=repr(error))
            finally:
                window.destroy()
        def load_window():
            try:
                demo.events.put(("ok",calculate(root,demo.path,"cpu",True),demo.path))
                window.after(400,verify_window)
            except Exception as error:
                smoke.update(passed=False,error=repr(error)); window.destroy()
        window.after(500,load_window)
    window.mainloop()
    if a.gui_smoke:
        (root/"outputs/window_verification.json").write_text(json.dumps(smoke,ensure_ascii=False,indent=2),encoding="utf-8")
        if not smoke.get("passed"):
            raise RuntimeError(f"Window verification failed: {smoke}")


if __name__=="__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
