# Собственное обучение HERIDAL

Графики: training.png. Валидация тренера проводится по тайлам; итоговый VOC AP — по полным снимкам.

Завершённых эпох в журнале: 31. Причина остановки: Остановлено по общему бюджету; сохранён последний полный epoch.
Фактические загрузчики: {'train': 1, 'val': 1}. Полная история batch и resume — config_initial.json и launch_history/; суммарное время — budget_snapshot.json.

## Фактические аргументы Ultralytics

```yaml
agnostic_nms: false
amp: true
angle: 1.0
augment: false
auto_augment: randaugment
batch: 8
bgr: 0.0
box: 7.5
cache: disk
cfg: null
channels_last: null
classes: null
close_mosaic: 0
cls: 0.5
cls_pw: 0.0
cls_remap: true
compile: false
conf: null
copy_paste: 0.0
copy_paste_mode: flip
cos_lr: false
cutmix: 0.0
data: C:\Users\shandolando\Documents\PSU\ПСУ\CV\data\heridal_prepared\dataset.yaml
degrees: 180.0
deterministic: true
device: '0'
dfl: 1.5
dgrad: 0.5
dis: 6.0
distill_model: null
dlam: 1.0
dlog: 1.0
dnn: false
dropout: 0.0
dynamic: false
embed: null
epochs: 100
erasing: 0.4
exist_ok: true
fliplr: 0.5
flipud: 0.5
format: torchscript
fraction: 1.0
freeze: 10
hsv_h: 0.015
hsv_s: 0.4
hsv_v: 0.3
imgsz: 1024
iou: null
kobj: 1.0
line_width: null
lr0: 0.001
lrf: 0.01
mask_ratio: 4
max_det: 300
mixup: 0.0
mode: train
model: C:\Users\shandolando\Documents\PSU\ПСУ\CV\yolo11s.pt
momentum: 0.937
mosaic: 0.0
multi_scale: 0.0
name: heridal_04_frozen_backbone
nbs: 64
nms: null
opset: null
optimize: false
optimizer: AdamW
overlap_mask: true
patience: 12
perspective: 0.0
plots: true
pose: 12.0
pretrained: true
profile: false
project: C:\Users\shandolando\Documents\PSU\ПСУ\CV\runs\heridal
quantize: null
rect: false
resume: false
retina_masks: false
rle: 1.0
save: true
save_conf: false
save_crop: false
save_dir: C:\Users\shandolando\Documents\PSU\ПСУ\CV\runs\heridal\heridal_04_frozen_backbone
save_frames: false
save_json: false
save_period: -1
save_txt: false
scale: 0.15
seed: 42
shear: 0.0
show: false
show_boxes: true
show_conf: true
show_labels: true
simplify: true
single_cls: false
source: null
split: val
stream_buffer: false
task: detect
tile: false
tile_overlap: 0.2
time: null
tracker: tracktrack.yaml
translate: 0.1
val: true
verbose: true
vid_stride: 1
visualize: false
warmup_bias_lr: 0.1
warmup_epochs: 2.0
warmup_momentum: 0.8
weight_decay: 0.0005
workers: 2
workspace: null

```
