"""Optional SAM 2.1 backend. Cache masks on disk, never mutate tracking state."""
import os
import gc
from concurrent.futures import CancelledError
import tempfile
import hashlib
import json
import threading
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import OrderedDict
import cv2
import numpy as np

_LOCK = threading.RLock()
_PARTIAL = {}

def settings():
    mode = os.environ.get("ARAVOLA_SAM_MODE", "balanced").lower()
    return {"fast": (32, 640), "balanced": (48, 960), "quality": (48, 0)}.get(mode, (48, 960))

def check(key):
    pass

def release(torch, device):
    gc.collect()
    if device == "cuda": torch.cuda.empty_cache()
    elif device == "mps": torch.mps.empty_cache()

def device_for(torch):
    requested = os.environ.get("ARAVOLA_SAM_DEVICE", "auto").lower()
    available = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    if requested != "auto":
        if not available.get(requested): raise RuntimeError(f"Unavailable SAM device: {requested}")
        return requested
    return next(d for d in ("cuda", "mps", "cpu") if available[d])

def cache_dir(key):
    root = Path(os.environ.get("ARAVOLA_CACHE_DIR", str(Path.home()/".aravola"/"sam_masks")))
    return root / hashlib.sha256(repr(key).encode()).hexdigest()

def progress(item):
    try: return _PROGRESS.get(_key(item), "")
    except Exception: return ""

def _key(item):
    path = os.path.abspath(item['path'])
    st = os.stat(path)
    return (path, st.st_mtime_ns, st.st_size, item.get('type'), item.get('_sam_anchor'), tuple(item.get('_sam_box') or ()), tuple(item['_sam_point']) if item.get('_sam_point') is not None else None, os.environ.get('ARAVOLA_SAM_CHECKPOINT', 'assets/models/sam2.1_hiera_small.pt'), 'p25-progressive-v1', settings())

def _build(item, key):
    import torch
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    checkpoint = key[7]
    if not Path(checkpoint).is_file(): raise FileNotFoundError(checkpoint)
    device = device_for(torch)
    config = 'configs/sam2.1/sam2.1_hiera_s.yaml'
    anchor, box, point = key[4:7]
    window, limit, _, _ = key[-1]
    torch.set_num_threads(2)
    report(f"SAM2: device={device}, window={window}, decode_limit={limit}")
    dest = cache_dir(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='building-', dir=dest.parent))
    masks = staging/'masks'; masks.mkdir()
    cap = None
    def read():
        ok, f = cap.read()
        if not ok: raise IOError('Cannot decode requested frame')
        return resize(f)
    def resize(f):
        h,w = f.shape[:2]
        if limit and max(h,w)>limit:
            scale=limit/max(h,w)
            f=cv2.resize(f,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        return f
    def save(idx, mask):
        check(key)
        target=masks/f'{idx:08d}.png'
        tmp=masks/f'{idx:08d}.tmp.png'
        if not cv2.imwrite(str(tmp),mask.astype(np.uint8)*255): raise IOError('Mask write failed')
        with _LOCK: tmp.replace(target)
        partial = item.get('partial')
        if partial:
            preview = Path(partial)/target.name
            temp = preview.with_suffix('.tmp.png')
            shutil.copyfile(target, temp)
            temp.replace(preview)
    try:
        check(key)
        if item.get('type') == 'image':
            image=cv2.imread(key[0]); count=1; anchor=0
            if image is None: raise ValueError('Cannot decode image')
            image=resize(image)
        else:
            cap=cv2.VideoCapture(key[0]); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not 0 <= anchor < count: raise ValueError('Invalid video anchor/frame count')
            cap.set(cv2.CAP_PROP_POS_FRAMES,anchor); image=read()
        h,w=image.shape[:2]
        b=np.array(box,dtype=np.float32)*[w,h,w,h]
        p=None if point is None else np.array([point],dtype=np.float32)*[w,h]
        with torch.inference_mode():
            ip=SAM2ImagePredictor(build_sam2(config,checkpoint,device=device,apply_postprocessing=False))
            ip.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            candidates,scores,_=ip.predict(point_coords=p,point_labels=None if p is None else np.ones(1,dtype=np.int32),box=b,multimask_output=False)
            seed=candidates[int(np.argmax(scores))].astype(bool)
            del ip,candidates,scores,image
            release(torch,device)
            if item.get('seed'):
                selected = cv2.imread(item['seed'], cv2.IMREAD_GRAYSCALE)
                if selected is not None:
                    selected = cv2.resize(selected, (w,h), interpolation=cv2.INTER_NEAREST)>127
                    if selected.any():
                        overlap = np.count_nonzero(seed & selected)/max(1,np.count_nonzero(seed | selected))
                        if overlap < .65: seed = selected
            if not seed.any(): raise ValueError('Empty SAM selection')
            save(anchor,seed)
            with _LOCK: _PARTIAL[key]=(staging,count)
            seen={anchor}
            if count>1:
                predictor=build_sam2_video_predictor(config,checkpoint,device=device,apply_postprocessing=False)
                for direction in (1,-1):
                    start=anchor; boundary=seed
                    while (start<count-1 if direction==1 else start>0):
                        check(key)
                        end=min(count-1,start+window-1) if direction==1 else max(0,start-window+1)
                        lo,hi=sorted((start,end))
                        with tempfile.TemporaryDirectory(prefix='aravola_window_') as td:
                            cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
                            for idx in range(lo,hi+1):
                                check(key)
                                if not cv2.imwrite(str(Path(td)/f'{idx-lo:08d}.jpg'),read(),[cv2.IMWRITE_JPEG_QUALITY,95]): raise IOError('Frame write failed')
                            state=predictor.init_state(video_path=td,offload_video_to_cpu=True,offload_state_to_cpu=True)
                            predictor.add_new_mask(state,frame_idx=start-lo,obj_id=1,mask=boundary)
                            last=None
                            stream = predictor.propagate_in_video(state,start_frame_idx=start-lo,reverse=direction<0)
                            try:
                                for idx,ids,logits in stream:
                                    check(key)
                                    mask=(logits[list(ids).index(1),0]>0).cpu().numpy()
                                    actual=lo+idx
                                    if actual!=start: save(actual,mask)
                                    seen.add(actual)
                                    if actual==end: last=mask.copy()
                                    report(f'SAM2: {len(seen)}/{count} frames ({100*len(seen)//count}%)')
                            finally:
                                stream.close()
                            del state
                            if last is not None: del logits
                            release(torch,device)
                        if last is None or not last.any(): raise RuntimeError('Subject lost at window boundary; reselect closer to visible subject')
                        boundary=last; start=end
                del predictor
            if len(seen)!=count: raise RuntimeError('Incomplete SAM sequence')
        check(key)
        (staging/'complete.json').write_text(json.dumps({'count':count}))
        with _LOCK:
            if not dest.exists(): staging.rename(dest)
            _PARTIAL.pop(key,None)
        return dest,count
    finally:
        if cap is not None: cap.release()
        with _LOCK: _PARTIAL.pop(key,None)
        if staging.exists(): shutil.rmtree(staging)
        release(torch,device)



def report(message):
    print(message, flush=True)

if __name__ == '__main__':
    import sys
    payload = json.loads(Path(sys.argv[1]).read_text())
    key = tuple(tuple(v) if isinstance(v, list) else v for v in payload['key'])
    if payload['item'].get('type') != 'image' and os.environ.get('ARAVOLA_TRACK_ENGINE','hybrid') != 'sam2':
        from hybrid_worker import build
        build(payload['item'], key, cache_dir(key), device_for, report)
    else:
        _build(payload['item'], key)
