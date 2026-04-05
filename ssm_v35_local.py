# ══════════════════════════════════════════════════════════════════════════════
# SSM — Surveillance Smarter Model v3.5  (LOCAL VERSION)
# Base: v3 (proven mAP=0.1172 @ ep12)
#
# Architecture:
#   Phase 1 (training):        backbone = yolo26x.pt  → train neck/head
#   Phase 2 (knowledge bank):  backbone = yolo26x.pt  → extract features, build bank
#   Phase 3 (inference):       backbone = yolo26n.pt  + nn.Linear(128→128) projection
#                              projection được train nhẹ (freeze hết, chỉ update proj)
#                              để map yolo26n feature space → yolo26x bank space
#
# ── Cài đặt môi trường ────────────────────────────────────────────────────────
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#   pip install albumentations roboflow ultralytics scikit-learn tqdm opencv-python
#   pip install matplotlib
#
# ── Chạy ──────────────────────────────────────────────────────────────────────
#   export ROBOFLOW_API_KEY="nb0hWkhhYDJO0zKBWaOb"   # Linux/Mac
#   set ROBOFLOW_API_KEY=nb0hWkhhYDJO0zKBWaOb          # Windows CMD
#   python ssm_v35_local.py
# ══════════════════════════════════════════════════════════════════════════════

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 1 — Dependencies
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import os, json, time, random, math, warnings, sys
import subprocess
import multiprocessing

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
from pathlib import Path
from albumentations import (
    Compose, Resize, Normalize, HorizontalFlip,
    RandomBrightnessContrast, GaussNoise, BboxParams,
    RandomScale, PadIfNeeded, RandomCrop
)
from albumentations.pytorch import ToTensorV2
from tqdm.auto import tqdm
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')

# ── Device detection ──────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_PATH  = Path(__file__).parent
DATA_ROOT  = BASE_PATH / 'roboflow_datasets'
OUTPUT_DIR = BASE_PATH / 'outputs_v35'
DATA_ROOT.mkdir(exist_ok=True, parents=True)
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

print(f'Device     : {DEVICE}')
print(f'Data root  : {DATA_ROOT}')
print(f'Output dir : {OUTPUT_DIR}')
if torch.cuda.is_available():
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'GPU        : {torch.cuda.get_device_name(0)} ({gb:.1f} GB)')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 2 — Config
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMG_SIZE      = 416
NUM_EPOCHS    = 30
WARMUP_EPOCHS = 2
PATIENCE      = 8
LR            = 1e-3
LR_BACKBONE   = 3e-4
WEIGHT_DECAY  = 5e-4
LR_ETA_MIN    = 1e-4
GRAD_CLIP     = 1.0
SEED          = 42

MAX_BATCHES_PER_EPOCH = 2000

CONCEPT_DIM = 128
ANCHOR_K    = 4
EXPLORER_K  = 4
N_CONCEPTS  = ANCHOR_K + EXPLORER_K
NECK_DIM    = CONCEPT_DIM * 2

N_PROTO   = 64
PROTO_DIM = CONCEPT_DIM

STRIDES  = [8, 32]
G_SIZES  = [IMG_SIZE // s for s in STRIDES]

TASK_CONF_THRESH = {
    'smoking': 0.35, 'fire': 0.30, 'fall': 0.30,
    'crowd':   0.25, 'anomaly': 0.30,
}
TASK_NMS_IOU = {
    'smoking': 0.35, 'fire': 0.50, 'fall': 0.40,
    'crowd':   0.60, 'anomaly': 0.45,
}
CONF_THRESH = min(TASK_CONF_THRESH.values())
NMS_IOU     = 0.45
IOU_THRESH  = 0.5

HS_TOP_K    = 64
HS_AMPLIFY  = 2.0
HS_SUPPRESS = 0.3

N_COARSE = 16
N_FINE   = 32

PHYSICAL_ATTRS = {
    'smoking': [1.0, 0.2, 0.1],
    'fire':    [0.0, 0.7, 0.9],
    'fall':    [1.0, 0.8, 0.0],
    'crowd':   [0.8, 0.5, 0.6],
    'anomaly': [0.6, 0.9, 0.3],
}

TASKS   = {'smoking': 0, 'fire': 1, 'fall': 2, 'crowd': 3, 'anomaly': 4}
N_TASKS = len(TASKS)
ID2TASK = {v: k for k, v in TASKS.items()}

TASK_CLASSES = {
    'smoking': ['smoking','cigarette','vaping','smoke','smoker',
                'person-smoking','person','hand','mouth','unknown'],
    'fire':    ['fire','flame','smoke','firesmoke','fire-smoke',
                'fire_smoke','burning','ember','heat','unknown'],
    'fall':    ['fall','fallen','lying','person-fall','unknown'],
    'crowd':   ['crowd','person','people','pedestrian','human'],
    'anomaly': ['violence','fight','fighting','assault','abnormal',
                'anomaly','suspicious','vandalism','theft','robbery',
                'aggression','punch','kick','weapon','unknown'],
}

LAMBDA_OBJ   = 1.0
LAMBDA_CLS   = 0.5
LAMBDA_BBOX  = 2.0
LAMBDA_PHYS  = 0.1
LAMBDA_DIV   = 0.002
LAMBDA_ORTHO = 0.0005
LAMBDA_PROTO = 0.005

TASK_LOSS_WEIGHT = {
    'smoking': 3.0, 'fire': 2.0, 'fall': 1.5,
    'crowd':   0.8, 'anomaly': 1.0,
}

MULTI_TASK_DIST = {1: 0.30, 2: 0.35, 3: 0.20, 4: 0.10, 5: 0.05}
N_SYNTHETIC_VAL = 3000

MAX_SAMPLES_PER_TASK = 4000

# Backbone weights
BACKBONE_TRAIN = 'yolo26x.pt'   # Phase 1 train + Phase 2 bank
BACKBONE_INFER = 'yolo26n.pt'   # Phase 3 inference

# Projection training config
PROJ_EPOCHS    = 10
PROJ_LR        = 1e-3
PROJ_MAX_PAIRS = 5000   # số ảnh dùng để train projection

if torch.cuda.is_available():
    _mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    BATCH_SIZE = 32 if _mem >= 15.0 else 24 if _mem >= 10.0 else 16 if _mem >= 6.0 else 8
    print(f'GPU mem: {_mem:.1f}GB → BATCH_SIZE={BATCH_SIZE}')
else:
    BATCH_SIZE = 4
    print(f'No CUDA → BATCH_SIZE={BATCH_SIZE} (CPU/MPS mode)')

if sys.platform == 'win32':
    NUM_WORKERS = 0
else:
    NUM_WORKERS = min(4, multiprocessing.cpu_count() // 2)
print(f'NUM_WORKERS: {NUM_WORKERS}')

API_KEY = os.environ.get('ROBOFLOW_API_KEY', 'nb0hWkhhYDJO0zKBWaOb')

ROBOFLOW_DATASETS = [
    ('smoking1',  'swu-0zxgm',                        'smoking-detection-wpiwp',                    2),
    ('smoking2',  'toby-ai',                           'smoking-kn0gv',                              2),
    ('smoking3',  'project-i6bzi',                     'smoking-person-detection-ec7ec',          None),
    ('smoking4',  'new-workspace-8tfgz',               'cigarettes-detection-4xvub',              None),
    ('smoking5',  'cigarettedetection-bxzzm',          'cigarette-detection-qgqhn',               None),
    ('smoking6',  'truong-jbsna',                      'detect-smoking-behavior',                 None),
    ('smoking7',  'cigarette-7k8kb',                   'cigarette-2uvvq',                         None),
    ('smoking9',  'lppro',                             'smoking-detection-yg80w',                 None),
    ('smoking11', 'yolov8-jymgm',                      'cigarette-wkkgi',                         None),
    ('fire1',     'aaa-wnmkr',                         'firesmoke-z0e2b',                         None),
    ('fire2',     'vietnam-national-university-vtwut', 'firesmoke-detection',                     None),
    ('fire3',     'middle-east-tech-university',       'fire-and-smoke-detection-hiwia',          None),
    ('fall1',     'evvin',                             'fall-detection-acou5',                    None),
    ('fall2',     'roboflow-universe-projects',        'fall-detection-ca3o8',                       4),
    ('fall3',     'brainhack22',                       'fallen-people---training-dataset-complete',None),
    ('crowd1',    'ricky-sambora',          'crowd-detection-7suou',          7),
    ('crowd2',    'wx',                     'crowdhuman-aclcg',               1),
    ('crowd3',    'benkon',                 'human-crowd-3',                  1),
    ('crowd4',    'crowd-dataset',          'crowd-counting-dataset-w3o7w',   1),
    ('crowd5',    'objectdetection-1gccs',  'crowdhuman-dtwxp',               1),
    ('anomaly1',  'abnormal-behavior-detection',       'abnormal-behavior-detection-5geje',       None),
    ('anomaly2',  'syaddad',                           'rwf-2000-only-violence-hfvsm',            None),
    ('anomaly3',  'psm-ou5fu',                         'violence-weapon-detection',               None),
    ('anomaly4',  'hutech-ullwp',                      'violence-detection-zktak',                None),
]

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True

set_seed(SEED)

PHYS_TENSOR = torch.tensor(
    [PHYSICAL_ATTRS[ID2TASK[i]] for i in range(N_TASKS)],
    dtype=torch.float32, device=DEVICE
)

print('Config OK ✓  SSM v3.5 (LOCAL)')

def autocast_ctx():
    if DEVICE.type == 'cuda':
        return torch.amp.autocast('cuda')
    else:
        import contextlib
        return contextlib.nullcontext()

def make_scaler():
    if DEVICE.type == 'cuda':
        return torch.amp.GradScaler('cuda')
    else:
        class DummyScaler:
            def scale(self, loss): return loss
            def unscale_(self, opt): pass
            def step(self, opt): opt.step()
            def update(self): pass
        return DummyScaler()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 3 — Download Datasets
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from roboflow import Roboflow

def download_dataset(workspace, project, version=1):
    ddir = DATA_ROOT / f'{project}_v{version}'
    if ddir.exists() and any(ddir.iterdir()):
        print(f'  ✓ {project} cached'); return ddir
    print(f'  ↓ {project}...')
    rf = Roboflow(api_key=API_KEY)
    for attempt in range(3):
        try:
            proj = rf.workspace(workspace).project(project)
            try:    proj.version(version).download('coco', location=str(ddir))
            except Exception:
                versions = proj.versions()
                latest   = max(v.version for v in versions)
                ddir     = DATA_ROOT / f'{project}_v{latest}'
                proj.version(latest).download('coco', location=str(ddir))
            return ddir
        except Exception as e:
            if attempt == 2: print(f'  ✗ {e}')
            time.sleep(3)
    return None

dataset_paths = {}
for task_key, ws, proj, ver in ROBOFLOW_DATASETS:
    task_name = ''.join(c for c in task_key if not c.isdigit())
    path = download_dataset(ws, proj, ver or 1)
    if path:
        dataset_paths[task_key] = {'path': path, 'task': task_name}
print(f'\nLoaded {len(dataset_paths)} datasets ✓')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 4 — Data Utils
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CLASS_TO_TASK = {}
for tn, cls_list in TASK_CLASSES.items():
    for cls in cls_list:
        CLASS_TO_TASK[cls.lower()] = tn

def map_class(name):
    k = name.lower().strip()
    if k in CLASS_TO_TASK: return CLASS_TO_TASK[k]
    for key, tn in CLASS_TO_TASK.items():
        if key in k or k in key: return tn
    if any(x in k for x in ['smoke','cigarette','vape']): return 'smoking'
    if any(x in k for x in ['fire','flame','burn']):      return 'fire'
    if any(x in k for x in ['fall','lie','lying']):       return 'fall'
    if any(x in k for x in ['person','people','crowd']):  return 'crowd'
    return 'anomaly'

def generate_crowd_group_bboxes(dataset_paths, min_persons=2):
    from ultralytics import YOLO
    yolo = YOLO(BACKBONE_INFER)   # nano đủ dùng cho crowd bbox detection
    crowd_keys = [k for k in dataset_paths if dataset_paths[k]['task'] == 'crowd']
    if not crowd_keys: return
    print(f'\n  Generating crowd group bboxes for {len(crowd_keys)} datasets...')
    for key in crowd_keys:
        ddir = dataset_paths[key]['path']
        for split in ['train', 'valid']:
            ann_f   = ddir / split / '_annotations.coco.json'
            synth_f = ddir / split / '_annotations_group.coco.json'
            if synth_f.exists():
                try:
                    with open(synth_f) as _f: json.load(_f)
                    print(f'    ✓ {key}/{split} cached'); continue
                except Exception:
                    print(f'    ⚠ {key}/{split} corrupt → regenerating')
                    synth_f.unlink()
            if not ann_f.exists(): continue
            with open(ann_f) as f: coco = json.load(f)
            new_anns = []; ann_id = 0
            idir = ddir / split
            for img_info in tqdm(coco.get('images', [])[:500], desc=f'{key}/{split}', leave=False):
                img_path = idir / img_info['file_name']
                if not img_path.exists(): continue
                iw, ih = int(img_info['width']), int(img_info['height'])
                results = yolo(str(img_path), classes=[0], conf=0.3, verbose=False)
                boxes   = results[0].boxes
                if boxes is None or len(boxes) == 0: continue
                xyxy = boxes.xyxy.cpu().numpy()
                if len(xyxy) < min_persons: continue
                used    = [False]*len(xyxy)
                cx_arr  = (xyxy[:,0]+xyxy[:,2])/2; cy_arr = (xyxy[:,1]+xyxy[:,3])/2
                avg_w   = float((xyxy[:,2]-xyxy[:,0]).mean())
                dist_th = avg_w * 5.0
                groups  = []
                for i in range(len(xyxy)):
                    if used[i]: continue
                    group = [i]; used[i] = True
                    for j in range(i+1, len(xyxy)):
                        if used[j]: continue
                        if math.sqrt((cx_arr[i]-cx_arr[j])**2+(cy_arr[i]-cy_arr[j])**2) < dist_th:
                            group.append(j); used[j] = True
                    if len(group) >= min_persons: groups.append(group)
                for group in groups:
                    gb = xyxy[group]
                    x1,y1 = float(gb[:,0].min()), float(gb[:,1].min())
                    x2,y2 = float(gb[:,2].max()), float(gb[:,3].max())
                    nb = [max(0.,min(1.,x1/iw)), max(0.,min(1.,y1/ih)),
                          max(0.,min(1.,x2/iw)), max(0.,min(1.,y2/ih))]
                    bw,bh = nb[2]-nb[0], nb[3]-nb[1]
                    if bw<0.05 or bh<0.05 or bw*bh>0.8: continue
                    new_anns.append({
                        'id': ann_id, 'image_id': int(img_info['id']),
                        'category_id': 1,
                        'bbox': [float(nb[0]*iw), float(nb[1]*ih),
                                 float(bw*iw),    float(bh*ih)],
                        'area': float(bw*iw*bh*ih), 'iscrowd': 0
                    })
                    ann_id += 1
            if not new_anns: continue
            with open(synth_f, 'w') as f:
                json.dump({'images': coco['images'],
                           'categories': [{'id':1,'name':'crowd'}],
                           'annotations': new_anns}, f)
            print(f'    ✓ {key}/{split}: {len(new_anns)} group bboxes')

try:
    generate_crowd_group_bboxes(dataset_paths)
except Exception as e:
    print(f'  ⚠ crowd pseudo-label failed: {e}')

def load_safe_image(path):
    img = cv2.imread(str(path))
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.mean() < 1.0 or img.mean() > 253.0: return None
    return img

def parse_coco(path, split, dataset_task=None):
    group_f = path / split / '_annotations_group.coco.json'
    ann_f   = group_f if group_f.exists() else path / split / '_annotations.coco.json'
    idir    = path / split
    if not ann_f.exists(): return []
    try:
        with open(ann_f) as f: coco = json.load(f)
    except Exception as e:
        print(f'  ⚠ corrupt JSON {ann_f.name}: {e} → skip')
        if ann_f == group_f and group_f.exists():
            group_f.unlink()
        return []
    imgs = {i['id']: i for i in coco.get('images', [])}
    cats = {c['id']: c['name'] for c in coco.get('categories', [])}
    out  = []
    for a in coco.get('annotations', []):
        img = imgs.get(a['image_id'])
        if not img: continue
        p = idir / img['file_name']
        if not p.exists(): continue
        b = a['bbox']; iw,ih = img['width'], img['height']
        if iw<=0 or ih<=0 or b[2]<=0 or b[3]<=0: continue
        nb = [max(0,min(1,b[0]/iw)), max(0,min(1,b[1]/ih)),
              max(0,min(1,(b[0]+b[2])/iw)), max(0,min(1,(b[1]+b[3])/ih))]
        if (nb[2]-nb[0])<1e-3 or (nb[3]-nb[1])<1e-3: continue
        tn = dataset_task if dataset_task is not None \
             else map_class(cats.get(a.get('category_id', 0), 'unknown'))
        out.append({'path': str(p), 'bbox': nb, 'task': tn,
                    'task_id': TASKS[tn], 'physical': PHYSICAL_ATTRS[tn]})
    return out

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 5 — Datasets & Augmentation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GRID_LAYOUTS = {
    1: [(0.00,0.00,1.00,1.00)],
    2: [(0.00,0.00,0.50,1.00),(0.50,0.00,1.00,1.00)],
    3: [(0.00,0.00,1.00,0.50),(0.00,0.50,0.50,1.00),(0.50,0.50,1.00,1.00)],
    4: [(0.00,0.00,0.50,0.50),(0.50,0.00,1.00,0.50),
        (0.00,0.50,0.50,1.00),(0.50,0.50,1.00,1.00)],
    5: [(0.00,0.00,0.33,0.50),(0.33,0.00,0.67,0.50),(0.67,0.00,1.00,0.50),
        (0.00,0.50,0.50,1.00),(0.50,0.50,1.00,1.00)],
}
SMALL_BBOX_THRESH = 0.05
CROP_PADDING      = 0.25

def smart_crop(img, bbox_norm, padding=CROP_PADDING):
    H, W = img.shape[:2]
    bx1,by1,bx2,by2 = bbox_norm
    bw,bh = bx2-bx1, by2-by1
    if bw*bh >= SMALL_BBOX_THRESH: return img, bbox_norm
    pad_x = min(bw*padding*(1/max(bw,0.01)), 0.5)
    pad_y = min(bh*padding*(1/max(bh,0.01)), 0.5)
    cx1=max(0.,bx1-pad_x*bw); cy1=max(0.,by1-pad_y*bh)
    cx2=min(1.,bx2+pad_x*bw); cy2=min(1.,by2+pad_y*bh)
    px1,py1=int(cx1*W),int(cy1*H); px2,py2=int(cx2*W),int(cy2*H)
    if px2<=px1 or py2<=py1: return img, bbox_norm
    cropped = img[py1:py2, px1:px2]
    cw,ch = cx2-cx1, cy2-cy1
    return cropped, [max(0.,min(1.,(bx1-cx1)/max(cw,1e-6))),
                     max(0.,min(1.,(by1-cy1)/max(ch,1e-6))),
                     max(0.,min(1.,(bx2-cx1)/max(cw,1e-6))),
                     max(0.,min(1.,(by2-cy1)/max(ch,1e-6)))]

def make_composite(task_pool, n_tasks):
    tasks_available = [t for t in TASKS if task_pool.get(t)]
    chosen = random.sample(tasks_available, min(n_tasks, len(tasks_available)))
    layout = GRID_LAYOUTS[len(chosen)]
    canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    annots = []
    for task_name, (rx1,ry1,rx2,ry2) in zip(chosen, layout):
        px1,py1=int(rx1*IMG_SIZE),int(ry1*IMG_SIZE)
        px2,py2=int(rx2*IMG_SIZE),int(ry2*IMG_SIZE)
        rw,rh=max(px2-px1,1),max(py2-py1,1)
        s = random.choice(task_pool[task_name])
        img = load_safe_image(s['path'])
        if img is None:
            img=np.zeros((rh,rw,3),dtype=np.uint8); bbox_in_region=s['bbox']
        else:
            img,bbox_in_region=smart_crop(img,s['bbox']); img=cv2.resize(img,(rw,rh))
        canvas[py1:py2, px1:px2] = img
        bx1,by1,bx2,by2 = bbox_in_region
        nbx1=rx1+bx1*(rx2-rx1); nby1=ry1+by1*(ry2-ry1)
        nbx2=rx1+bx2*(rx2-rx1); nby2=ry1+by2*(ry2-ry1)
        if (nbx2-nbx1)<0.01 or (nby2-nby1)<0.01: continue
        annots.append({'task_id': TASKS[task_name], 'task': task_name,
                       'bbox': [nbx1,nby1,nbx2,nby2], 'physical': PHYSICAL_ATTRS[task_name]})
    return canvas, annots

train_tf = Compose([
    Resize(IMG_SIZE,IMG_SIZE), HorizontalFlip(p=0.5),
    RandomBrightnessContrast(p=0.3), GaussNoise(p=0.2),
    Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]), ToTensorV2()
], bbox_params=BboxParams(format='albumentations', label_fields=['task_ids'], min_visibility=0.1))

smoking_tf = Compose([
    Resize(IMG_SIZE*2,IMG_SIZE*2), RandomCrop(IMG_SIZE,IMG_SIZE),
    HorizontalFlip(p=0.5), RandomBrightnessContrast(p=0.4), GaussNoise(p=0.3),
    Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]), ToTensorV2()
], bbox_params=BboxParams(format='albumentations', label_fields=['task_ids'], min_visibility=0.3))

fire_tf = Compose([
    Resize(int(IMG_SIZE*1.5),int(IMG_SIZE*1.5)), RandomCrop(IMG_SIZE,IMG_SIZE),
    HorizontalFlip(p=0.5), RandomBrightnessContrast(p=0.5), GaussNoise(p=0.2),
    Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]), ToTensorV2()
], bbox_params=BboxParams(format='albumentations', label_fields=['task_ids'], min_visibility=0.2))

val_tf = Compose([
    Resize(IMG_SIZE,IMG_SIZE),
    Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]), ToTensorV2()
])

TASK_TRANSFORMS = {'smoking': smoking_tf, 'fire': fire_tf}

class TrainDataset(Dataset):
    def __init__(self, dataset_paths):
        all_samples = []
        for info in dataset_paths.values():
            all_samples.extend(parse_coco(info['path'], 'train', dataset_task=info.get('task')))
        buckets = {t: [] for t in TASKS}
        for s in all_samples: buckets[s['task']].append(s)
        for t in buckets: random.shuffle(buckets[t])
        counts = {t: len(v) for t,v in buckets.items() if v}
        median_cnt = sorted(counts.values())[len(counts)//2]
        if MAX_SAMPLES_PER_TASK is not None:
            for t in buckets:
                if len(buckets[t]) > MAX_SAMPLES_PER_TASK:
                    buckets[t] = buckets[t][:MAX_SAMPLES_PER_TASK]
        print(f'\n  [train] Raw counts:')
        for t,c in sorted(counts.items()):
            capped = len(buckets[t])
            cap_flag = f' → capped {capped:,}' if MAX_SAMPLES_PER_TASK and c > MAX_SAMPLES_PER_TASK else ''
            flag = ' ← small, will oversample' if c < median_cnt//2 else ''
            print(f'    {t:10s}: {c:7,}{cap_flag}{flag}')
        self.samples = []
        for bucket in buckets.values(): self.samples.extend(bucket)
        random.shuffle(self.samples)
        total = sum(len(buckets[t]) for t in buckets if buckets[t])
        print(f'  [train] Total: {len(counts)} tasks, {total:,} samples\n')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s   = self.samples[idx]
        img = load_safe_image(s['path'])
        if img is None: img = np.zeros((IMG_SIZE,IMG_SIZE,3), np.uint8)
        bbox = s['bbox']
        tf = TASK_TRANSFORMS.get(s['task'], train_tf)
        try:
            aug  = tf(image=img, bboxes=[bbox], task_ids=[s['task_id']])
            img  = aug['image']
            bbox = list(aug['bboxes'][0]) if aug['bboxes'] else bbox
        except Exception:
            aug  = train_tf(image=img, bboxes=[bbox], task_ids=[s['task_id']])
            img  = aug['image']
            bbox = list(aug['bboxes'][0]) if aug['bboxes'] else bbox
        if torch.is_tensor(img) and torch.isnan(img).any():
            img = torch.zeros_like(img)
        bboxes    = torch.zeros(5,4);   bboxes[0]    = torch.tensor(bbox)
        task_ids  = torch.full((5,),-1,dtype=torch.long); task_ids[0] = s['task_id']
        physicals = torch.zeros(5,3);   physicals[0] = torch.tensor(s['physical'])
        return {'image': img, 'bbox': bboxes, 'task_id': task_ids,
                'physical': physicals, 'n_obj': 1}

class SyntheticValDataset(Dataset):
    def __init__(self, dataset_paths):
        pool = {t: [] for t in TASKS}
        for info in dataset_paths.values():
            for s in parse_coco(info['path'], 'valid', dataset_task=info.get('task')):
                pool[s['task']].append(s)
        for t in pool: random.shuffle(pool[t])
        thresholds = []
        cumsum = 0.0
        for n,prob in sorted(MULTI_TASK_DIST.items()):
            cumsum += prob; thresholds.append((cumsum,n))
        present_val = {t: len(pool[t]) for t in TASKS if pool.get(t)}
        print(f'  Val pool: ' + ' | '.join(f'{t}={n}' for t,n in present_val.items()))
        print(f'\n  Building {N_SYNTHETIC_VAL} synthetic val images...')
        self.items = []
        for _ in range(N_SYNTHETIC_VAL):
            r = random.random()
            n_tasks = thresholds[-1][1]
            for thresh,n in thresholds:
                if r < thresh: n_tasks=n; break
            img,anns = make_composite(pool, n_tasks)
            if anns:
                self.items.append({'image': img, 'annotations': anns, 'n_tasks': n_tasks})
        print(f'  Synthetic val total: {len(self.items)} images')

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img  = val_tf(image=item['image'].copy())['image']
        if torch.is_tensor(img) and torch.isnan(img).any():
            img = torch.zeros_like(img)
        MAX_OBJ = 5
        bboxes    = torch.zeros(MAX_OBJ,4)
        task_ids  = torch.full((MAX_OBJ,),-1,dtype=torch.long)
        physicals = torch.zeros(MAX_OBJ,3)
        for i,a in enumerate(item['annotations'][:MAX_OBJ]):
            bboxes[i]=torch.tensor(a['bbox']); task_ids[i]=a['task_id']
            physicals[i]=torch.tensor(a['physical'])
        return {'image': img, 'bbox': bboxes, 'task_id': task_ids,
                'physical': physicals, 'n_obj': len(item['annotations'])}

def collate_fn(batch):
    return {'image':    torch.stack([b['image']    for b in batch]),
            'bbox':     torch.stack([b['bbox']     for b in batch]),
            'task_id':  torch.stack([b['task_id']  for b in batch]),
            'physical': torch.stack([b['physical'] for b in batch]),
            'n_obj':    [b['n_obj'] for b in batch]}

print('Loading datasets...')
train_ds = TrainDataset(dataset_paths)
val_ds   = SyntheticValDataset(dataset_paths)

class TaskBalancedSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, batch_size):
        self.batch_size = batch_size
        self.task_idx   = {t: [] for t in TASKS}
        for i,s in enumerate(dataset.samples):
            self.task_idx[s['task']].append(i)
        self.active_tasks = [t for t in TASKS if len(self.task_idx[t]) > 0]
        n_active       = len(self.active_tasks)
        self.per_task  = max(1, batch_size // n_active)
        sizes_list     = sorted(len(self.task_idx[t]) for t in self.active_tasks)
        median_len     = sizes_list[len(sizes_list)//2]
        raw_batches    = max(1, median_len // self.per_task)
        self.n_batches = min(raw_batches, MAX_BATCHES_PER_EPOCH)

    def __len__(self): return self.n_batches * self.batch_size

    def __iter__(self):
        target = self.n_batches * self.per_task
        pools  = {}
        for t in self.active_tasks:
            idx = self.task_idx[t].copy(); random.shuffle(idx)
            while len(idx) < target:
                extra = self.task_idx[t].copy(); random.shuffle(extra); idx.extend(extra)
            pools[t] = idx[:target]
        indices = []
        for b in range(self.n_batches):
            batch = []
            for t in self.active_tasks:
                s = b*self.per_task; batch.extend(pools[t][s:s+self.per_task])
            random.shuffle(batch); indices.extend(batch)
        return iter(indices)

task_sampler = TaskBalancedSampler(train_ds, BATCH_SIZE)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=task_sampler,
                      num_workers=NUM_WORKERS, collate_fn=collate_fn,
                      pin_memory=(DEVICE.type=='cuda'), drop_last=True)
val_dl = DataLoader(val_ds, batch_size=min(16, BATCH_SIZE*2), shuffle=False,
                    num_workers=NUM_WORKERS, collate_fn=collate_fn,
                    pin_memory=(DEVICE.type=='cuda'))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 6 — Model Architecture
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class MAPBoostBackbone(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        if weights is None:
            weights = BACKBONE_TRAIN
        from ultralytics import YOLO
        yolo = YOLO(weights); self.yolo_model = yolo.model
        self._weights_name = weights
        target_p3 = IMG_SIZE//8; target_p5 = IMG_SIZE//32
        DETECT_TYPES = ('Detect','v10Detect','OBB','Segment','Pose','RTDETRDecoder','WorldDetect')
        captured = {}; temp_hooks = []
        def make_hook(idx, layer_type):
            def h(mod, inp, out):
                if any(layer_type==t for t in DETECT_TYPES): return
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    captured[idx] = (out.shape[1], out.shape[2])
            return h
        for idx,layer in enumerate(self.yolo_model.model):
            temp_hooks.append(layer.register_forward_hook(make_hook(idx, type(layer).__name__)))
        with torch.no_grad():
            try: self.yolo_model(torch.zeros(1,3,IMG_SIZE,IMG_SIZE))
            except Exception: pass
        for h in temp_hooks: h.remove()
        p3_idx = max((i for i,(ch,sp) in captured.items() if sp==target_p3), default=None)
        p5_idx = max((i for i,(ch,sp) in captured.items() if sp==target_p5), default=None)
        assert p3_idx is not None and p5_idx is not None
        p3_ch=captured[p3_idx][0]; p5_ch=captured[p5_idx][0]
        self.p3_idx=p3_idx; self.p5_idx=p5_idx
        self.gs_p3=target_p3; self.gs_p5=target_p5
        self.lat_p3=nn.Sequential(nn.Conv2d(p3_ch,64,1,bias=False),nn.BatchNorm2d(64),nn.SiLU())
        self.lat_p5=nn.Sequential(nn.Conv2d(p5_ch,128,1,bias=False),nn.BatchNorm2d(128),nn.SiLU())
        self.freeze_boundary = p3_idx // 2

    def forward(self, x):
        stop_at = max(self.p3_idx, self.p5_idx)
        y=[]; out=x; p3_out=p5_out=None
        for i,layer in enumerate(self.yolo_model.model):
            if i > stop_at: break
            f = getattr(layer, 'f', -1)
            if f == -1: pass
            elif isinstance(f, int): out = y[f]
            else: out = [y[j] if j!=-1 else out for j in f]
            out = layer(out); y.append(out)
            if i == self.p3_idx and isinstance(out, torch.Tensor): p3_out = out
            if i == self.p5_idx and isinstance(out, torch.Tensor): p5_out = out
        assert p3_out is not None and p5_out is not None
        return self.lat_p3(p3_out), self.lat_p5(p5_out)


class CALConceptNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.p5_up    = nn.Sequential(nn.Conv2d(128,64,1,bias=False),nn.BatchNorm2d(64),nn.SiLU())
        self.fuse_conv= nn.Sequential(nn.Conv2d(128,CONCEPT_DIM,3,padding=1,bias=False),
                                      nn.BatchNorm2d(CONCEPT_DIM),nn.SiLU())
        self.p5_fuse  = nn.Sequential(nn.Conv2d(CONCEPT_DIM+128,CONCEPT_DIM,1,bias=False),
                                      nn.BatchNorm2d(CONCEPT_DIM),nn.SiLU())
        _cq = torch.randn(N_CONCEPTS, CONCEPT_DIM) * 0.1
        self.concept_q = nn.Parameter(_cq)
        self.concept_q.register_hook(
            lambda g: torch.zeros_like(g) if torch.isnan(g).any()
                      else g * min(1.0, 0.1/(g.norm()+1e-8)))
        self.q_proj    = nn.Linear(CONCEPT_DIM, CONCEPT_DIM)
        self.k_proj    = nn.Linear(CONCEPT_DIM, CONCEPT_DIM)
        self.v_proj    = nn.Linear(CONCEPT_DIM, CONCEPT_DIM)
        self.anchor_mlp   = nn.Linear(CONCEPT_DIM, CONCEPT_DIM)
        self.explorer_mlp = nn.Sequential(nn.Linear(CONCEPT_DIM,CONCEPT_DIM),nn.ReLU(),
                                          nn.Linear(CONCEPT_DIM,CONCEPT_DIM))
        self.explorer_amp = nn.Sequential(nn.Linear(CONCEPT_DIM,CONCEPT_DIM),
                                          nn.LayerNorm(CONCEPT_DIM))
        self.gate        = nn.Sequential(nn.Linear(CONCEPT_DIM,1),nn.Sigmoid())
        self.inject_norm = nn.LayerNorm(CONCEPT_DIM)
        self.attn_temp   = nn.Parameter(torch.ones(1)*3.0)

    def forward(self, p3, p5):
        B = p3.size(0)
        H_p3, W_p3 = p3.shape[2], p3.shape[3]
        p5_up   = F.interpolate(self.p5_up(p5), size=(H_p3,W_p3), mode='nearest')
        spatial = self.fuse_conv(torch.cat([p3,p5_up], dim=1))
        seq     = spatial.flatten(2).transpose(1,2)
        Q       = self.q_proj(self.concept_q.unsqueeze(0).expand(B,-1,-1))
        K       = self.k_proj(seq); V = self.v_proj(seq)
        temp    = self.attn_temp.clamp(0.5, 10.0)
        attn_logits = torch.bmm(Q, K.transpose(1,2)) * temp / math.sqrt(CONCEPT_DIM)
        attn_logits = attn_logits.clamp(-20.0, 20.0)
        attn   = F.softmax(attn_logits, dim=-1)
        tokens = torch.bmm(attn, V)
        T_anc  = tokens[:,:ANCHOR_K]; T_exp = tokens[:,ANCHOR_K:]
        anc_out  = self.anchor_mlp(T_anc)
        exp_base = self.explorer_mlp(T_exp)
        exp_amp  = self.explorer_amp(exp_base)
        g        = self.gate(exp_base.mean(1,keepdim=True))
        exp_out  = exp_base + g * exp_amp
        global_feat = torch.cat([anc_out.mean(1), exp_out.mean(1)], dim=-1)
        all_tokens  = torch.cat([anc_out, exp_out], dim=1)
        token_ctx  = torch.bmm(attn.transpose(1,2), all_tokens)
        token_map  = self.inject_norm(token_ctx)
        token_map  = token_map.transpose(1,2).view(B, CONCEPT_DIM, H_p3, W_p3)
        spatial_enh = spatial + token_map
        p3_d       = F.adaptive_avg_pool2d(spatial_enh, (p5.shape[2],p5.shape[3]))
        p5_concept = self.p5_fuse(torch.cat([p5,p3_d], dim=1))
        eps = 1e-8
        attn_entropy = -(attn * (attn+eps).log()).sum(dim=1)
        max_entropy  = math.log(attn.shape[2])
        obj_prior    = (1.0 - attn_entropy/(max_entropy+eps))
        obj_prior    = obj_prior.view(B, 1, H_p3, W_p3)
        return spatial_enh, p5_concept, global_feat, {
            'anchor_tokens':   anc_out,
            'explorer_tokens': exp_out,
            'all_tokens':      all_tokens,
            'obj_prior_p3':    obj_prior,
        }


class DPFDetectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        OUT = 1 + N_TASKS + 4 + 3
        self.prototypes = nn.Parameter(torch.randn(N_PROTO, PROTO_DIM)*0.02)
        self.scale_heads = nn.ModuleList([
            nn.Sequential(nn.Conv2d(CONCEPT_DIM,CONCEPT_DIM,3,padding=1,bias=False),
                          nn.BatchNorm2d(CONCEPT_DIM),nn.SiLU(),
                          nn.Conv2d(CONCEPT_DIM,PROTO_DIM,1,bias=False),
                          nn.BatchNorm2d(PROTO_DIM),nn.SiLU()),
            nn.Sequential(nn.Conv2d(CONCEPT_DIM,CONCEPT_DIM,3,padding=1,bias=False),
                          nn.BatchNorm2d(CONCEPT_DIM),nn.SiLU(),
                          nn.Conv2d(CONCEPT_DIM,PROTO_DIM,1,bias=False),
                          nn.BatchNorm2d(PROTO_DIM),nn.SiLU()),
        ])
        self.out_proj = nn.Sequential(
            nn.Linear(PROTO_DIM+2, 128), nn.GELU(), nn.Linear(128, OUT))
        for layer in self.out_proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.01)
                if layer.bias is not None: nn.init.zeros_(layer.bias)
        self.out_proj[-1].bias.data[0] = -4.0
        self.cls_prototypes = nn.Parameter(torch.randn(N_TASKS, CONCEPT_DIM)*0.02)

    def forward(self, spatial, p5_concept, all_tokens=None, obj_prior_p3=None):
        feats   = [spatial, p5_concept]
        outputs = []
        if all_tokens is not None:
            tok_n           = F.normalize(all_tokens, dim=-1, eps=1e-6)
            proto_n_global  = F.normalize(self.prototypes, dim=-1, eps=1e-6)
            token_proto_sim = torch.einsum('bkd,nd->bkn', tok_n, proto_n_global)
            proto_score     = token_proto_sim.max(dim=1).values
            proto_weights   = torch.softmax(proto_score*3.0, dim=-1).detach()
        else:
            proto_weights = None
        for scale_i, (feat, head) in enumerate(zip(feats, self.scale_heads)):
            loc_feat = head(feat)
            B,D,H,W  = loc_feat.shape
            loc_flat = loc_feat.permute(0,2,3,1)
            loc_n    = F.normalize(loc_flat, dim=-1, eps=1e-6)
            proto_n  = F.normalize(self.prototypes, dim=-1, eps=1e-6)
            sim      = torch.einsum('bhwd,nd->bhwn', loc_n, proto_n)
            if proto_weights is not None:
                log_pw = torch.log(proto_weights.clamp(min=1e-6))
                sim    = (sim + 0.5*log_pw.unsqueeze(1).unsqueeze(1)).clamp(-6.0, 2.0)
                topk_temp = 5.0
            else:
                topk_temp = 10.0
            topk_w,topk_idx = sim.topk(8, dim=-1)
            topk_w   = F.softmax(topk_w*topk_temp, dim=-1)
            topk_p   = self.prototypes[topk_idx]
            agg_feat = (topk_w.unsqueeze(-1)*topk_p).sum(-2)
            gi = torch.arange(W, device=feat.device, dtype=torch.float32)/max(W-1,1)
            gj = torch.arange(H, device=feat.device, dtype=torch.float32)/max(H-1,1)
            gi_map = gi.view(1,1,W).expand(B,H,W)
            gj_map = gj.view(1,H,1).expand(B,H,W)
            pos_enc = torch.stack([gi_map,gj_map], dim=-1)
            pred = self.out_proj(torch.cat([agg_feat,pos_enc], dim=-1))
            if scale_i == 0 and obj_prior_p3 is not None:
                prior = obj_prior_p3.permute(0,2,3,1)
                pred_obj_boosted = pred[...,:1] + 0.2 * prior.detach()
                pred = torch.cat([pred_obj_boosted, pred[...,1:]], dim=-1)
            outputs.append(pred)
        return outputs


class SSM(nn.Module):
    """Phase 1 & 2: backbone = yolo26x (high accuracy, feature quality)."""
    def __init__(self, backbone_weights=None):
        super().__init__()
        self.backbone = MAPBoostBackbone(weights=backbone_weights or BACKBONE_TRAIN)
        self.neck     = CALConceptNeck()
        self.head     = DPFDetectionHead()

    def forward(self, x):
        p3, p5                                 = self.backbone(x)
        spatial, p5_concept, global_feat, meta = self.neck(p3, p5)
        preds = self.head(spatial, p5_concept,
                          all_tokens=meta['all_tokens'],
                          obj_prior_p3=meta.get('obj_prior_p3'))
        return {'preds': preds, 'global_feat': global_feat,
                'neck_meta': meta, 'cls_protos': self.head.cls_prototypes,
                'spatial_feats': [spatial, p5_concept]}

    def backbone_params(self):  return list(self.backbone.parameters())
    def neck_head_params(self): return (list(self.neck.parameters()) +
                                        list(self.head.parameters()))


class SSMLite(nn.Module):
    """
    Phase 3 inference: backbone = yolo26n (fast deploy).
    Neck + head weights được copy từ SSM(yolo26x) Phase 1.
    global_feat được map qua projection trước khi lookup knowledge bank.
    """
    def __init__(self):
        super().__init__()
        self.backbone = MAPBoostBackbone(weights=BACKBONE_INFER)
        self.neck     = CALConceptNeck()
        self.head     = DPFDetectionHead()

    def forward(self, x):
        p3, p5                                 = self.backbone(x)
        spatial, p5_concept, global_feat, meta = self.neck(p3, p5)
        preds = self.head(spatial, p5_concept,
                          all_tokens=meta['all_tokens'],
                          obj_prior_p3=meta.get('obj_prior_p3'))
        return {'preds': preds, 'global_feat': global_feat,
                'neck_meta': meta, 'cls_protos': self.head.cls_prototypes,
                'spatial_feats': [spatial, p5_concept]}

    def load_neck_head_from(self, ssm_model):
        """Copy neck + head weights từ SSM(yolo26x) → SSMLite(yolo26n)."""
        self.neck.load_state_dict(ssm_model.neck.state_dict())
        self.head.load_state_dict(ssm_model.head.state_dict())
        print(f'  ✓ SSMLite: neck+head weights transferred ({BACKBONE_TRAIN}→{BACKBONE_INFER})')


# ── Khởi tạo model Phase 1 với yolo26x ───────────────────────────────────────
model = SSM().to(DEVICE)
bp  = sum(p.numel() for p in model.backbone.parameters())
np_ = sum(p.numel() for p in model.neck.parameters())
hp  = sum(p.numel() for p in model.head.parameters())
print(f'\n📊 SSM v3.5  backbone={BACKBONE_TRAIN}  total={(bp+np_+hp)/1e6:.3f}M params')

with torch.no_grad():
    dummy = torch.randn(2,3,IMG_SIZE,IMG_SIZE).to(DEVICE)
    out   = model(dummy)
    p3_s  = out['preds'][0].shape; p5_s = out['preds'][1].shape
    G_SIZES = [p3_s[1], p5_s[1]]
    OUT_CH  = p3_s[-1]
    print(f'  G_SIZES={G_SIZES}  OUT_CH={OUT_CH}  Forward OK ✓')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 7 — Loss
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def assign_targets(gt_bboxes, gt_task_ids, gs):
    B        = gt_bboxes.shape[0]
    obj_mask = torch.zeros(B,gs,gs,dtype=torch.bool)
    cls_tgt  = torch.zeros(B,gs,gs,dtype=torch.long)
    bbox_tgt = torch.zeros(B,gs,gs,4)
    phys_tgt = torch.zeros(B,gs,gs,3)
    cell_size = 1.0/gs
    NEIGHBOR_THRESH = 0.4
    for b in range(B):
        for n in range(gt_task_ids.shape[1]):
            tid = gt_task_ids[b,n].item()
            if tid < 0: continue
            bx1,by1,bx2,by2 = gt_bboxes[b,n].tolist()
            cx,cy = (bx1+bx2)/2,(by1+by2)/2
            bw,bh = bx2-bx1,by2-by1
            gxf,gyf = cx*gs,cy*gs
            gi,gj   = min(int(gxf),gs-1),min(int(gyf),gs-1)
            dx,dy   = gxf-(gi+0.5),gyf-(gj+0.5)
            cells   = [(gi,gj)]
            if abs(dx)>NEIGHBOR_THRESH:
                ni=gi+(1 if dx>0 else -1)
                if 0<=ni<gs: cells.append((ni,gj))
            if abs(dy)>NEIGHBOR_THRESH:
                nj=gj+(1 if dy>0 else -1)
                if 0<=nj<gs: cells.append((gi,nj))
            phys = PHYSICAL_ATTRS[ID2TASK[tid]]
            for (ci,cj) in cells:
                if obj_mask[b,cj,ci]:
                    if bw*bh >= bbox_tgt[b,cj,ci,2].item()*bbox_tgt[b,cj,ci,3].item():
                        continue
                cell_cx=(ci+0.5)/gs; cell_cy=(cj+0.5)/gs
                dx_norm=max(-0.99,min(0.99,(cx-cell_cx)/(cell_size*0.5)))
                dy_norm=max(-0.99,min(0.99,(cy-cell_cy)/(cell_size*0.5)))
                obj_mask[b,cj,ci]=True; cls_tgt[b,cj,ci]=tid
                bbox_tgt[b,cj,ci]=torch.tensor([dx_norm,dy_norm,bw,bh])
                phys_tgt[b,cj,ci]=torch.tensor(phys)
    return obj_mask, cls_tgt, bbox_tgt, phys_tgt

def focal_bce(pred, target, alpha=0.25, gamma=2.0):
    bce   = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    p     = torch.sigmoid(pred)
    pos_m = (target>0.5); neg_m = ~pos_m
    pos_w = alpha*(1-p[pos_m])**gamma
    neg_w = (1-alpha)*p[neg_m]**gamma
    n_pos = pos_m.sum().clamp(min=1)
    pos_loss = (pos_w*bce[pos_m]).sum()/n_pos
    neg_loss = (neg_w*bce[neg_m]).mean() if neg_m.any() else pred.sum()*0
    return pos_loss + neg_loss

def compute_loss(out, batch):
    gt_bbox = batch['bbox'].to(DEVICE)
    gt_tid  = batch['task_id'].to(DEVICE)
    losses=[]; gate_vals=[]
    n_pos=0; pos_tids=torch.tensor([],dtype=torch.long,device=DEVICE)
    L_cls=torch.tensor(0.,device=DEVICE)
    L_bbox=torch.tensor(0.,device=DEVICE)
    L_phys=torch.tensor(0.,device=DEVICE)
    gate_t = torch.zeros(N_TASKS, device=DEVICE)

    for pred,gs in zip(out['preds'], G_SIZES):
        obj_mask,cls_tgt,bbox_tgt,phys_tgt = assign_targets(gt_bbox, gt_tid, gs)
        obj_mask=obj_mask.to(DEVICE); cls_tgt=cls_tgt.to(DEVICE)
        bbox_tgt=bbox_tgt.to(DEVICE); phys_tgt=phys_tgt.to(DEVICE)

        pred_obj      = pred[...,0]
        pred_cls      = pred[...,1:1+N_TASKS]
        pred_bbox_raw = pred[...,1+N_TASKS:5+N_TASKS]
        pred_bbox     = torch.cat([torch.tanh(pred_bbox_raw[...,:2]),
                                   torch.sigmoid(pred_bbox_raw[...,2:])], dim=-1)
        pred_phys = torch.sigmoid(pred[...,5+N_TASKS:])

        L_obj = focal_bce(pred_obj, obj_mask.float())
        n_pos = obj_mask.sum().item()

        if n_pos > 0:
            L_bbox = F.smooth_l1_loss(pred_bbox[obj_mask], bbox_tgt[obj_mask])
            pp=pred_phys[obj_mask]; pt=phys_tgt[obj_mask]
            valid = ~torch.isnan(pp).any(dim=-1)
            L_phys = F.mse_loss(pp[valid], pt[valid]) if valid.any() else pred_obj.sum()*0
        else:
            L_cls=pred_cls.sum()*0; L_bbox=pred_bbox.sum()*0; L_phys=pred_phys.sum()*0

        if n_pos > 0:
            pb=pred_bbox[obj_mask]; gb=bbox_tgt[obj_mask]
            pw=pb[...,2].clamp(0.01,1); ph=pb[...,3].clamp(0.01,1)
            gw=gb[...,2].clamp(0.01,1); gh=gb[...,3].clamp(0.01,1)
            cell_size=1.0/gs
            dcx=(pb[...,0]-gb[...,0]).abs()*cell_size*0.5
            dcy=(pb[...,1]-gb[...,1]).abs()*cell_size*0.5
            iw=(torch.min(pw,gw)-dcx).clamp(0)
            ih=(torch.min(ph,gh)-dcy).clamp(0)
            inter=iw*ih; union=pw*ph+gw*gh-inter+1e-6
            cell_iou=(inter/union).clamp(0,1).detach()

            pos_tids = cls_tgt[obj_mask]
            gate_t   = torch.zeros(N_TASKS, device=DEVICE)
            for t in range(N_TASKS):
                tmask=(pos_tids==t)
                gate_t[t]=cell_iou[tmask].mean() if tmask.any() else torch.tensor(0.,device=DEVICE)
            cell_gates = gate_t[pos_tids]
            tw = torch.tensor([TASK_LOSS_WEIGHT[ID2TASK[t.item()]] for t in pos_tids],
                              device=DEVICE, dtype=torch.float32)
            log_probs  = F.log_softmax(pred_cls[obj_mask], dim=-1)
            correct_lp = log_probs[torch.arange(n_pos,device=DEVICE), pos_tids]
            L_cls  = -(correct_lp*cell_gates*tw).mean()
            gate   = cell_iou.mean()
            pos_obj_sig = torch.sigmoid(pred_obj[obj_mask])
            L_obj_hinge = F.relu(0.5-pos_obj_sig).mean()*0.5
        else:
            gate=torch.zeros(1,device=DEVICE).squeeze()
            L_obj_hinge=torch.tensor(0.,device=DEVICE)

        scale_loss = (LAMBDA_OBJ*L_obj + LAMBDA_OBJ*L_obj_hinge +
                      LAMBDA_BBOX*L_bbox + LAMBDA_CLS*L_cls +
                      LAMBDA_PHYS*L_phys*gate)
        losses.append(scale_loss); gate_vals.append(gate)

    total     = sum(losses)
    gate_mean = torch.stack(gate_vals).mean().detach()

    def div_loss(tok):
        norms=tok.norm(dim=-1,keepdim=True).clamp(min=1e-6)
        tn=tok/norms; sim=torch.bmm(tn,tn.transpose(1,2))
        mask=~torch.eye(tok.shape[1],dtype=torch.bool,device=tok.device)
        raw=sim[:,mask].abs().mean().clamp(0,2)
        if raw.requires_grad: raw.register_hook(lambda g: g.clamp(-0.1,0.1))
        return raw

    meta   = out['neck_meta']
    L_div  = (div_loss(meta['anchor_tokens'])+div_loss(meta['explorer_tokens']))/2
    pn     = F.normalize(out['cls_protos'], dim=-1, eps=1e-6)
    L_ortho= (pn@pn.T-torch.eye(N_TASKS,device=DEVICE)).pow(2).sum().clamp(0,10)

    if n_pos>0 and len(pos_tids)>0:
        gf_anc  = out['global_feat'][:,:CONCEPT_DIM]
        gf_n    = F.normalize(gf_anc, dim=-1, eps=1e-6)
        cp_n    = F.normalize(out['cls_protos'], dim=-1, eps=1e-6)
        logits  = gf_n @ cp_n.T
        gt_task   = pos_tids.mode().values
        gt_task_b = gt_task.expand(logits.shape[0])
        L_proto   = F.cross_entropy(logits*1.0, gt_task_b)
        if not torch.isfinite(L_proto): L_proto=torch.tensor(0.,device=DEVICE)
    else:
        L_proto = torch.tensor(0.,device=DEVICE)

    total = (total + LAMBDA_DIV*L_div + gate_mean**2*LAMBDA_ORTHO*L_ortho +
             LAMBDA_PROTO*L_proto)

    if torch.isnan(total) or torch.isinf(total):
        total = sum(p.sum()*0 for p in out['preds'])

    compute_loss._last = {
        'div':    L_div.item(),
        'orth':   L_ortho.item(),
        'gate':   gate_mean.item(),
        'gate_t': gate_t.detach().cpu().tolist(),
        'hinge':  L_obj_hinge.item() if isinstance(L_obj_hinge,torch.Tensor) else 0.0,
    }
    return total

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 8 — Decode + NMS + mAP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def decode_preds(preds, conf_thresh=CONF_THRESH, cross_sim=None):
    B        = preds[0].shape[0]
    all_dets = [[] for _ in range(B)]
    task_penalty = None
    if cross_sim is not None:
        mask = ~torch.eye(N_TASKS, dtype=torch.bool)
        task_penalty = [max(0.5, 1.0-0.3*cross_sim[tid][mask[tid]].mean().item())
                        for tid in range(N_TASKS)]
    for pred,gs in zip(preds, G_SIZES):
        cell_size  = 1.0/gs
        pred_obj   = torch.sigmoid(pred[...,0])
        pred_cls   = torch.softmax(pred[...,1:1+N_TASKS], dim=-1)
        pred_box   = pred[...,1+N_TASKS:5+N_TASKS]
        pred_phy   = torch.sigmoid(pred[...,5+N_TASKS:])
        cls_conf,cls_ids = pred_cls.max(dim=-1)
        scores = pred_obj*cls_conf
        for b in range(B):
            mask_b = scores[b]>conf_thresh
            if not mask_b.any(): continue
            rows,cols = mask_b.nonzero(as_tuple=True)
            for gj,gi in zip(rows.tolist(), cols.tolist()):
                score = scores[b,gj,gi].item()
                tid   = cls_ids[b,gj,gi].item()
                if task_penalty is not None and tid<len(task_penalty):
                    score = score*task_penalty[tid]
                if score < conf_thresh: continue
                br = pred_box[b,gj,gi]
                cx = (gi+0.5)/gs + torch.tanh(br[0]).item()*cell_size*0.5
                cy = (gj+0.5)/gs + torch.tanh(br[1]).item()*cell_size*0.5
                w  = torch.sigmoid(br[2]).item()
                h  = torch.sigmoid(br[3]).item()
                x1,y1=max(0,cx-w/2),max(0,cy-h/2)
                x2,y2=min(1,cx+w/2),min(1,cy+h/2)
                if x2<=x1 or y2<=y1: continue
                all_dets[b].append({'task_id': tid, 'task': ID2TASK.get(tid,'?'),
                                    'score': score, 'bbox': [x1,y1,x2,y2],
                                    'physical': pred_phy[b,gj,gi].tolist(),
                                    'cell': (gj,gi,gs)})
    return all_dets

def iou(a, b):
    ix1,iy1=max(a[0],b[0]),max(a[1],b[1])
    ix2,iy2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-6
    return inter/ua

def nms_multitask(dets, iou_thresh=NMS_IOU):
    from collections import defaultdict
    by_task = defaultdict(list)
    for d in dets: by_task[d['task_id']].append(d)
    kept = []
    for task_id,dlist in by_task.items():
        thresh=TASK_NMS_IOU.get(ID2TASK.get(task_id,''), iou_thresh)
        dlist=sorted(dlist, key=lambda x:x['score'], reverse=True)
        while dlist:
            best=dlist.pop(0); kept.append(best)
            dlist=[d for d in dlist if iou(best['bbox'],d['bbox'])<thresh]
    return kept

def compute_map(all_preds, all_gts, iou_thr=IOU_THRESH):
    from collections import defaultdict
    results=defaultdict(list); n_gt=defaultdict(int)
    for preds,gts in zip(all_preds, all_gts):
        for g in gts: n_gt[g['task_id']]+=1
        matched=set()
        for p in sorted(preds, key=lambda x:x['score'], reverse=True):
            best_i,best_iou=-1,0
            for gi,g in enumerate(gts):
                if g['task_id']!=p['task_id'] or gi in matched: continue
                v=iou(p['bbox'],g['bbox'])
                if v>best_iou: best_iou,best_i=v,gi
            is_tp=int(best_iou>=iou_thr and best_i>=0)
            if is_tp: matched.add(best_i)
            results[p['task_id']].append((p['score'],is_tp))
    aps={}
    for tid in range(N_TASKS):
        tn=ID2TASK[tid]; ng=n_gt[tid]
        if ng==0: aps[tn]=0.; continue
        res=sorted(results[tid], key=lambda x:x[0], reverse=True)
        if not res: aps[tn]=0.; continue
        tp,fp,prec,rec=0,0,[],[]
        for sc,itp in res:
            tp+=itp; fp+=1-itp
            prec.append(tp/(tp+fp)); rec.append(tp/ng)
        ap=sum(max((p for p,r in zip(prec,rec) if r>=t),default=0)
               for t in np.arange(0,1.1,0.1))/11
        aps[tn]=ap
    return np.mean(list(aps.values())), aps

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 10 — Phase 1: Training Loop  (backbone = yolo26x)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESUME_CKPT = OUTPUT_DIR / 'ssm_v35_best.pth'
START_EPOCH = 1
history     = []
best_map    = 0.0

if RESUME_CKPT.exists():
    print(f'\n  ⟳ Resuming from {RESUME_CKPT}...')
    ckpt_data = torch.load(RESUME_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt_data['model'])
    best_map   = ckpt_data.get('best_map', 0.0)
    history    = ckpt_data.get('history', [])
    START_EPOCH= ckpt_data.get('epoch', 0) + 1
    print(f'  ✓ Loaded ep{START_EPOCH-1}  best_mAP={best_map:.4f}')
else:
    print(f'\n  Starting fresh training  (backbone={BACKBONE_TRAIN})')

optimizer = torch.optim.AdamW([
    {'params': model.backbone_params(),  'lr': LR_BACKBONE, '_is_backbone': True},
    {'params': model.neck_head_params(), 'lr': LR},
], weight_decay=WEIGHT_DECAY)

warmup_sched = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS-WARMUP_EPOCHS, eta_min=LR_ETA_MIN)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup_sched,cosine_sched], milestones=[WARMUP_EPOCHS])

if START_EPOCH > 1:
    for _ in range(min(START_EPOCH-1, NUM_EPOCHS)):
        scheduler.step()
    if START_EPOCH > WARMUP_EPOCHS+1:
        model.backbone.requires_grad_(True)
        for pg in optimizer.param_groups:
            if pg.get('_is_backbone', False):
                pg['lr'] = LR_BACKBONE * 0.1

scaler     = make_scaler()
best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
patience_c = 0

@torch.no_grad()
def evaluate_map(m, loader, max_batches=None, conf_thresh=0.15):
    m.eval()
    all_preds, all_gts = [], []
    n_batches = max_batches or len(loader)
    for i,batch in enumerate(loader):
        if i >= n_batches: break
        imgs=batch['image'].to(DEVICE)
        gt_bbox=batch['bbox']; gt_tid=batch['task_id']; n_objs=batch['n_obj']
        with torch.no_grad():
            with autocast_ctx():
                out = m(imgs)
        raw = decode_preds(out['preds'], conf_thresh=conf_thresh)
        for b in range(imgs.shape[0]):
            all_preds.append(nms_multitask(raw[b]))
            gts=[{'task_id': gt_tid[b,n].item(), 'bbox': gt_bbox[b,n].tolist()}
                 for n in range(min(n_objs[b],5)) if gt_tid[b,n].item()>=0]
            all_gts.append(gts)
    return compute_map(all_preds, all_gts)

print(f'\n{"Ep":>3} {"Phase":>8} {"Loss":>7} {"mAP":>7} '
      f'{"Smk":>6}{"Fire":>6}{"Fall":>6}{"Cwd":>6}{"Anom":>6}')
print('─'*80)

for epoch in range(START_EPOCH, NUM_EPOCHS+1):
    is_warmup = epoch <= WARMUP_EPOCHS
    phase     = 'warmup' if is_warmup else 'full'
    model.train()

    if is_warmup:
        fb = model.backbone.freeze_boundary
        for i,layer in enumerate(model.backbone.yolo_model.model):
            if i<=fb: layer.requires_grad_(False); layer.eval()
            else:     layer.requires_grad_(True);  layer.train()
        model.backbone.lat_p3.requires_grad_(True)
        model.backbone.lat_p5.requires_grad_(True)
    else:
        model.backbone.requires_grad_(True); model.backbone.train()
        if epoch == WARMUP_EPOCHS+1:
            for pg in optimizer.param_groups:
                if pg.get('_is_backbone', False):
                    pg['lr'] = pg['lr']*0.1
            for sched in (scheduler.schedulers if hasattr(scheduler,'schedulers') else [scheduler]):
                if hasattr(sched, 'base_lrs'):
                    sched.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    tr_loss,n_valid,nan_cnt=0.,0,0
    gate_t_accum=[0.]*N_TASKS

    for batch in tqdm(train_dl, desc=f'Ep{epoch}', leave=False):
        imgs = batch['image'].to(DEVICE)
        optimizer.zero_grad()
        try:
            with autocast_ctx():
                out  = model(imgs)
                loss = compute_loss(out, batch)

            if torch.isnan(loss) or torch.isinf(loss):
                nan_cnt+=1; optimizer.zero_grad()
                if nan_cnt>10: break
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            has_nan = any(p.grad is not None and torch.isnan(p.grad).any()
                          for p in model.parameters())
            if has_nan:
                optimizer.zero_grad(); scaler.update()
                nan_cnt+=1
                if nan_cnt>10: break
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer); scaler.update()
            tr_loss += loss.item()
            last_t = getattr(compute_loss, '_last', {})
            for ti,gv in enumerate(last_t.get('gate_t', [])):
                gate_t_accum[ti] += gv
            n_valid += 1

        except RuntimeError as e:
            optimizer.zero_grad(); scaler = make_scaler()
            nan_cnt+=1
            if nan_cnt<=3: print(f'  RuntimeError ep{epoch}: {e}')
            if nan_cnt>10: break

    epoch_collapsed = (nan_cnt>10)
    if not epoch_collapsed: scheduler.step()
    avg_loss      = tr_loss/max(n_valid,1)
    map_score,aps = evaluate_map(model, val_dl)
    last          = getattr(compute_loss, '_last', {})

    print(f'{epoch:>3} {phase:>8} {avg_loss:>7.4f} {map_score:>7.4f}'
          f' {aps.get("smoking",0):>6.3f} {aps.get("fire",0):>6.3f}'
          f' {aps.get("fall",0):>6.3f} {aps.get("crowd",0):>6.3f}'
          f' {aps.get("anomaly",0):>6.3f}'
          f' gate={last.get("gate",0):.3f} div={last.get("div",0):.3f}'
          f' nan={nan_cnt}')
    history.append({'epoch':epoch,'phase':phase,'loss':avg_loss,'map':map_score,**aps})

    if epoch_collapsed:
        patience_c+=2
        if patience_c>=PATIENCE: print(f'  Early stop (collapse)'); break
    elif map_score > best_map:
        best_map=map_score
        best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        patience_c=0
        torch.save({'epoch':epoch,'model':best_state,'history':history,
                    'best_map':best_map,'aps':aps}, OUTPUT_DIR/'ssm_v35_best.pth')
        print(f'    ✓ Best mAP: {best_map:.4f}')
    else:
        patience_c+=1
        if patience_c>=PATIENCE: print(f'  Early stop ep{epoch}'); break

model.load_state_dict(best_state)
ckpt1 = OUTPUT_DIR/'ssm_v35_phase1.pth'
torch.save({'model': model.state_dict(), 'history': history, 'best_map': best_map}, ckpt1)
print(f'\nPhase 1 complete → {ckpt1} | best_mAP={best_map:.4f}')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 11 — Phase 2: Knowledge Bank  (backbone = yolo26x, giữ nguyên)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print('\n' + '═'*60)
print(f'PHASE 2 — Knowledge Bank  (backbone = {BACKBONE_TRAIN})')
print('═'*60)

model.eval()
for p in model.parameters():
    p.requires_grad = False

class FeatDataset(Dataset):
    def __init__(self, dataset_paths, max_per_task=3000):
        self.tf = val_tf; self.items = []
        raw = {t: [] for t in TASKS}
        for info in dataset_paths.values():
            for s in parse_coco(info['path'], 'train', dataset_task=info.get('task')):
                raw[s['task']].append(s['path'])
        for tn,paths in raw.items():
            random.shuffle(paths)
            for p in paths[:max_per_task]:
                self.items.append({'path': p, 'task': tn, 'tid': TASKS[tn]})

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        s   = self.items[idx]
        img = load_safe_image(s['path'])
        if img is None: img = np.zeros((IMG_SIZE,IMG_SIZE,3), np.uint8)
        img = self.tf(image=img)['image']
        if torch.isnan(img).any(): img = torch.zeros_like(img)
        return img, s['tid'], s['task']

feat_ds  = FeatDataset(dataset_paths)
feat_dl2 = DataLoader(feat_ds, batch_size=min(64,BATCH_SIZE*2),
                      shuffle=False, num_workers=0)

# Extract features từ SSM (yolo26x)
feat_bank = {t: [] for t in TASKS}
print(f'Extracting features via {BACKBONE_TRAIN}...')
with torch.no_grad():
    for imgs,tids,tnames in tqdm(feat_dl2, desc='Feats'):
        imgs = imgs.to(DEVICE)
        with autocast_ctx():
            p3,p5 = model.backbone(imgs)
            _,_,gf,_ = model.neck(p3,p5)
        for i,tn in enumerate(tnames):
            feat_bank[tn].append(gf[i].cpu())

feat_bank = {t: torch.stack(v) for t,v in feat_bank.items() if v}
for t in list(feat_bank.keys()):
    f = feat_bank[t]; ok = ~torch.isnan(f).any(dim=1); feat_bank[t] = f[ok]

print('\nHayStack...')
hs_scales = {}
for tn,feats in feat_bank.items():
    var  = (feats - feats.mean(0)).var(0)
    rank = var.argsort(descending=True)
    scale = torch.full((NECK_DIM,), HS_SUPPRESS)
    scale[rank[:HS_TOP_K]] = HS_AMPLIFY
    hs_scales[tn] = scale

print('\nHPRN...')
all_np = torch.cat(list(feat_bank.values()), 0).numpy()
km_c   = KMeans(n_clusters=N_COARSE, n_init=5, random_state=42).fit(all_np)
coarse_ctrs = torch.tensor(km_c.cluster_centers_, dtype=torch.float32)
fine_protos = {}; gamma_vals = {}
for tn in TASKS:
    if tn not in feat_bank: continue
    f  = feat_bank[tn].numpy()
    sc = hs_scales[tn].numpy()
    km_f = KMeans(n_clusters=min(N_FINE,len(f)), n_init=5, random_state=42).fit(f*sc)
    fine_protos[tn] = torch.tensor(km_f.cluster_centers_/(sc+1e-8), dtype=torch.float32)
    cv = float(f.var()); fi = float(km_f.inertia_/len(f))
    gamma_vals[tn] = float(np.clip(1.0 - fi/(cv+1e-6), 0.3, 0.9))
    print(f'  {tn:10s}: γ={gamma_vals[tn]:.3f}')

cross_sim = torch.zeros(N_TASKS, N_TASKS)
tlist = list(TASKS.keys())
for i,ti in enumerate(tlist):
    for j,tj in enumerate(tlist):
        if ti not in feat_bank or tj not in feat_bank: continue
        fi = F.normalize(feat_bank[ti].mean(0,keepdim=True), dim=-1)
        fj = F.normalize(feat_bank[tj].mean(0,keepdim=True), dim=-1)
        cross_sim[i,j] = (fi*fj).sum()

ckpt2 = OUTPUT_DIR/'ssm_v35_knowledge_bank.pth'
torch.save({
    'haystack':  {'scales': hs_scales},
    'hprn':      {'coarse_centers': coarse_ctrs, 'fine_protos': fine_protos,
                  'gamma': gamma_vals, 'cross_sim': cross_sim},
    'cls_protos': model.head.cls_prototypes.cpu(),
    'backbone':   BACKBONE_TRAIN,   # bank được build từ yolo26x
    'tasks':      TASKS,
}, ckpt2)
print(f'\nPhase 2 complete → {ckpt2}  (features from {BACKBONE_TRAIN})')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 12 — Phase 3: Train projection yolo26n → yolo26x space, rồi inference
#
# Ý tưởng đơn giản:
#   - SSMLite (yolo26n + neck/head từ Phase 1) extract global_feat
#   - global_feat có phân phối khác yolo26x vì backbone khác
#   - Train một nn.Linear(NECK_DIM, NECK_DIM) để map về cùng space với bank
#   - Freeze toàn bộ, chỉ update projection weights
#   - Loss = MSE giữa proj(nano_feat) và x_feat trên cùng ảnh
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print('\n' + '═'*60)
print(f'PHASE 3 — Train projection  ({BACKBONE_INFER} → {BACKBONE_TRAIN} space)')
print('═'*60)

# ── 3a: SSMLite với backbone yolo26n ─────────────────────────────────────────
lite_model = SSMLite().to(DEVICE)
lite_model.load_neck_head_from(model)
lite_model.eval()
for p in lite_model.parameters():
    p.requires_grad = False

# ── 3b: Projection layer (trainable, nhỏ) ────────────────────────────────────
# Chỉ có NECK_DIM*NECK_DIM + NECK_DIM params (256*256+256 = ~65K)
feat_proj = nn.Linear(NECK_DIM, NECK_DIM, bias=True).to(DEVICE)
nn.init.eye_(feat_proj.weight)    # identity init → stable training
nn.init.zeros_(feat_proj.bias)

# ── 3c: Thu thập cặp (nano_feat, x_feat) trên cùng ảnh ──────────────────────
class ProjPairDataset(Dataset):
    """Dataset trả về ảnh đã augment — 2 backbone sẽ forward trong training loop."""
    def __init__(self, dataset_paths, max_total=PROJ_MAX_PAIRS):
        self.tf    = val_tf
        self.paths = []
        all_paths  = []
        for info in dataset_paths.values():
            for s in parse_coco(info['path'], 'train', dataset_task=info.get('task')):
                all_paths.append(s['path'])
        random.shuffle(all_paths)
        self.paths = all_paths[:max_total]
        print(f'  Projection pairs: {len(self.paths)} images')

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = load_safe_image(self.paths[idx])
        if img is None: img = np.zeros((IMG_SIZE,IMG_SIZE,3), np.uint8)
        t = self.tf(image=img)['image']
        if torch.isnan(t).any(): t = torch.zeros_like(t)
        return t

proj_ds = ProjPairDataset(dataset_paths)
proj_dl = DataLoader(proj_ds, batch_size=min(32, BATCH_SIZE),
                     shuffle=True, num_workers=0, drop_last=False)

proj_optimizer = torch.optim.AdamW(feat_proj.parameters(),
                                   lr=PROJ_LR, weight_decay=1e-4)
proj_scaler    = make_scaler()

print(f'Training projection ({PROJ_EPOCHS} epochs, {len(proj_ds)} images)...')
proj_ckpt = OUTPUT_DIR / 'ssm_v35_proj.pth'

best_proj_loss = float('inf')
for ep in range(1, PROJ_EPOCHS+1):
    feat_proj.train()
    ep_loss = 0.; n_steps = 0
    for imgs in tqdm(proj_dl, desc=f'Proj ep{ep}', leave=False):
        imgs = imgs.to(DEVICE)
        proj_optimizer.zero_grad()
        with torch.no_grad():
            with autocast_ctx():
                # Target: yolo26x features (frozen SSM)
                p3x, p5x = model.backbone(imgs)
                _, _, gf_x, _ = model.neck(p3x, p5x)
                # Source: yolo26n features (frozen SSMLite)
                p3n, p5n = lite_model.backbone(imgs)
                _, _, gf_n, _ = lite_model.neck(p3n, p5n)

        # Chỉ proj có gradient
        with autocast_ctx():
            gf_n_proj = feat_proj(gf_n)                       # map nano → x space
            loss_mse  = F.mse_loss(gf_n_proj, gf_x.detach()) # align với x target
            # Cosine loss để bảo toàn direction, không chỉ magnitude
            loss_cos  = (1.0 - F.cosine_similarity(gf_n_proj, gf_x.detach())).mean()
            loss      = loss_mse + 0.5 * loss_cos

        proj_scaler.scale(loss).backward()
        proj_scaler.unscale_(proj_optimizer)
        torch.nn.utils.clip_grad_norm_(feat_proj.parameters(), 1.0)
        proj_scaler.step(proj_optimizer); proj_scaler.update()
        ep_loss += loss.item(); n_steps += 1

    avg = ep_loss / max(n_steps, 1)
    print(f'  Proj ep{ep:>2}: loss={avg:.5f}')
    if avg < best_proj_loss:
        best_proj_loss = avg
        torch.save({'proj': feat_proj.state_dict(),
                    'best_loss': best_proj_loss}, proj_ckpt)

# Load best projection weights
proj_data = torch.load(proj_ckpt, map_location=DEVICE, weights_only=False)
feat_proj.load_state_dict(proj_data['proj'])
feat_proj.eval()
print(f'\n  ✓ Projection trained  best_loss={best_proj_loss:.5f} → {proj_ckpt}')

# ── 3d: Load knowledge bank + build inference engine ─────────────────────────
kb = torch.load(ckpt2, map_location=DEVICE, weights_only=False)

class SSMInference:
    """
    Inference engine:
      backbone  : yolo26n (SSMLite, fast)
      neck/head : weights từ SSM yolo26x Phase 1
      proj      : nn.Linear(256→256) trained để align nano features → x bank space
      bank      : built từ yolo26x features → consistent sau projection
    """
    def __init__(self, lite_model, feat_proj, kb, device):
        self.model      = lite_model.eval()
        self.proj       = feat_proj.eval()
        self.device     = device
        self.tf         = val_tf
        self.hs_scales  = {t: v.to(device) for t,v in kb['haystack']['scales'].items()}
        self.fine_protos= {t: v.to(device) for t,v in kb['hprn']['fine_protos'].items()}
        self.gamma      = kb['hprn']['gamma']
        self.cls_protos = kb['cls_protos'].to(device)
        self.cross_sim  = kb['hprn'].get('cross_sim', None)
        self.phys_tensor= PHYS_TENSOR

    @torch.no_grad()
    def _sim_maps(self, spatial_feats, proj_gf):
        """
        Dùng spatial feats của nano backbone để tính sim với fine_protos từ x bank.
        proj_gf là global_feat đã project → x space, dùng để re-scale spatial lookup.
        """
        sim_maps = {}
        for sf,gs in zip(spatial_feats, G_SIZES):
            if sf is None: continue
            _,C,H,W = sf.shape
            feat_flat = sf[0].permute(1,2,0)   # (H,W,C)
            sim_maps[gs] = {}
            for tn in TASKS:
                if tn not in self.fine_protos: continue
                sc   = self.hs_scales.get(tn, torch.ones(C, device=self.device))
                sc_c = sc[:C] if sc.shape[0] > C else sc
                fs   = F.normalize(feat_flat * sc_c, dim=-1)
                fp   = F.normalize(self.fine_protos[tn][:,:C] * sc_c, dim=-1)
                sim_hw = torch.einsum('hwc,nc->hwn', fs, fp)
                sim_maps[gs][tn] = sim_hw.max(dim=-1).values
        return sim_maps

    @torch.no_grad()
    def predict(self, img_rgb, conf_thresh=CONF_THRESH, verbose=True):
        if img_rgb.dtype != np.uint8:
            img_rgb = (img_rgb*255).clip(0,255).astype(np.uint8)
        t = self.tf(image=img_rgb)['image'].unsqueeze(0).to(self.device)
        with autocast_ctx():
            out = self.model(t)

        # Project global_feat vào x space trước khi dùng bank
        gf_nano   = out['global_feat']              # (1, NECK_DIM)
        gf_mapped = self.proj(gf_nano)              # (1, NECK_DIM) in x space

        spatial_feats = out.get('spatial_feats', [None, None])
        sim_maps = self._sim_maps(spatial_feats, gf_mapped)
        dets = nms_multitask(decode_preds(
            out['preds'], conf_thresh, cross_sim=self.cross_sim)[0])

        if dets:
            # Global task confidence từ projected feature vs cls_protos (built từ x space)
            gf_n = F.normalize(gf_mapped, dim=-1)
            cp_n = F.normalize(self.cls_protos, dim=-1)
            global_task_conf = (gf_n @ cp_n.T).squeeze(0)  # (N_TASKS,)

            for d in dets:
                tn  = d['task']; g = self.gamma.get(tn, 0.6)
                gj,gi,gs = d.get('cell', (0, 0, G_SIZES[0]))
                fine_s = 0.5
                if gs in sim_maps and tn in sim_maps[gs]:
                    smap   = sim_maps[gs][tn]
                    j0     = min(gj, smap.shape[0]-1)
                    i0     = min(gi, smap.shape[1]-1)
                    fine_s = (smap[j0,i0].item()+1.0)/2.0

                # Kết hợp: detection score + fine_proto sim + global task conf
                gtc   = torch.sigmoid(global_task_conf[d['task_id']]).item()
                score = g * d['score'] + (1-g) * (0.7*fine_s + 0.3*gtc)

                pred_phys = torch.tensor(d['physical'], device=self.device)
                if pred_phys.norm() > 0.1:
                    phys_sims = F.cosine_similarity(
                        pred_phys.unsqueeze(0), self.phys_tensor, dim=-1)
                    phys_sim_for_task = phys_sims[d['task_id']].item()
                    score = score * (0.9 + 0.1*max(0., phys_sim_for_task))
                    best_phys_task = phys_sims.argmax().item()
                    if (best_phys_task != d['task_id'] and
                            phys_sims[best_phys_task].item()-phys_sim_for_task > 0.3):
                        score = score * 0.85
                d['score'] = score

        dets.sort(key=lambda x: x['score'], reverse=True)
        if verbose:
            tasks_found = sorted({d['task'] for d in dets})
            print(f'\n🔍 {len(dets)} detection(s) | tasks: {tasks_found or ["none"]}')
        return dets

engine = SSMInference(lite_model, feat_proj, kb, DEVICE)
print(f'\n  ✓ SSMInference ready  ({BACKBONE_INFER} backbone + projection)')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 13 — Final Evaluation + FPS benchmark
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print('\nFull mAP evaluation (SSMLite yolo26n backbone)...')
final_map, final_aps = evaluate_map(lite_model, val_dl)

dummy_in = torch.randn(1,3,IMG_SIZE,IMG_SIZE).to(DEVICE)

def bench_fps(m, n_warmup=10, n_bench=100):
    m.eval()
    with torch.no_grad():
        for _ in range(n_warmup): m(dummy_in)
    if DEVICE.type == 'cuda': torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_bench): m(dummy_in)
    if DEVICE.type == 'cuda': torch.cuda.synchronize()
    return n_bench / (time.time()-t0)

fps_heavy = bench_fps(model)       # SSM   yolo26x — train quality
fps_lite  = bench_fps(lite_model)  # SSMLite yolo26n — inference speed

print(f'\n{"═"*60}')
print(f'SSM v3.5 LOCAL — FINAL RESULTS')
print(f'  Device      : {DEVICE}')
print(f'  mAP@{IOU_THRESH:.1f}     : {final_map:.4f}  (SSMLite / {BACKBONE_INFER})')
for t,ap in sorted(final_aps.items()):
    bar = '█'*int(ap*20)
    print(f'  {t:10s}: {ap:.4f}  {bar}')
print(f'  FPS (heavy) : {fps_heavy:.1f}  ({BACKBONE_TRAIN})')
print(f'  FPS (lite)  : {fps_lite:.1f}  ({BACKBONE_INFER})')
print(f'  Speedup     : {fps_lite/max(fps_heavy,0.1):.2f}x')
print(f'  Proj params : {sum(p.numel() for p in feat_proj.parameters()):,}')
print(f'{"═"*60}')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL 14 — Visualizations + Save
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VIZ_DIR = OUTPUT_DIR / 'viz'
VIZ_DIR.mkdir(exist_ok=True)

TASK_COLORS = {
    'smoking':'#e74c3c','fire':'#e67e22',
    'fall':'#3498db','crowd':'#9b59b6','anomaly':'#2ecc71'
}

if len(history) > 1:
    epochs=[h['epoch'] for h in history]; losses=[h['loss'] for h in history]
    maps  =[h['map']   for h in history]
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    fig.suptitle('SSM v3.5 Training Dynamics', fontsize=12, fontweight='bold')
    axes[0].plot(epochs,losses,'b-o',markersize=4)
    axes[0].set_title('Loss'); axes[0].grid(True,alpha=0.3)
    axes[1].plot(epochs,maps,'g-o',markersize=4)
    axes[1].set_title('mAP@0.5'); axes[1].grid(True,alpha=0.3)
    for tn in TASKS:
        axes[1].plot(epochs, [h.get(tn,0) for h in history], '--', linewidth=1,
                     label=tn, color=TASK_COLORS[tn])
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(VIZ_DIR/'training_dynamics.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f'Viz saved → {VIZ_DIR}')

# Save final checkpoint (SSM heavy model)
torch.save({
    'model':   model.state_dict(),
    'config':  {'img_size': IMG_SIZE, 'tasks': TASKS,
                'id2task': ID2TASK, 'g_sizes': G_SIZES},
    'results': {'final_map': final_map, 'per_task': final_aps,
                'fps_heavy': fps_heavy, 'fps_lite': fps_lite,
                'device': str(DEVICE)},
    'history': history,
}, OUTPUT_DIR/'ssm_v35_final.pth')

# Save inference bundle (SSMLite + projection) — đủ để deploy
torch.save({
    'lite_model': lite_model.state_dict(),
    'proj':       feat_proj.state_dict(),
    'config':     {'img_size': IMG_SIZE, 'tasks': TASKS,
                   'id2task': ID2TASK, 'g_sizes': G_SIZES,
                   'backbone_train': BACKBONE_TRAIN,
                   'backbone_infer': BACKBONE_INFER},
    'results':    {'final_map': final_map, 'per_task': final_aps,
                   'fps_lite': fps_lite},
}, OUTPUT_DIR/'ssm_v35_deploy.pth')

with open(OUTPUT_DIR/'ssm_v35_history.json', 'w') as f:
    json.dump({'history': history, 'best_map': best_map, 'final_map': final_map,
               'final_aps': final_aps, 'fps_heavy': fps_heavy, 'fps_lite': fps_lite,
               'device': str(DEVICE), 'version': 'v3.5'}, f, indent=2)

print(f'\n✅ SSM v3.5 complete')
print(f'   Heavy model  : {OUTPUT_DIR}/ssm_v35_final.pth')
print(f'   Deploy bundle: {OUTPUT_DIR}/ssm_v35_deploy.pth')
print(f'   Knowledge bank: {ckpt2}')
print(f'   Projection    : {proj_ckpt}')

if __name__ == '__main__':
    pass
