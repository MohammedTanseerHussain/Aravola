"""Optional SAM 2.1 backend. Cache masks on disk, never mutate tracking state."""
import os
import sys
import subprocess
import time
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

_CACHE = OrderedDict()
_FAILED = set()
_JOBS = {}
_LOCK = threading.RLock()
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aravola-sam")
_PROGRESS = {}
_MODELS = {}
_CANCEL = {}
_ACTIVE = {}
_PARTIAL = {}
_CLOSING = False

def begin_shutdown():
    global _CLOSING
    with _LOCK:
        _CLOSING = True
        for event in _CANCEL.values():
            event.set()
        for job in _JOBS.values():
            job.cancel()

def shutdown_ready():
    with _LOCK:
        return all(job.done() for job in _JOBS.values())

def finish_shutdown():
    _POOL.shutdown(wait=True, cancel_futures=True)
    with _LOCK:
        _CACHE.clear()
        _JOBS.clear()
        _ACTIVE.clear()
        _CANCEL.clear()


from .resource_policy import settings, memory_gib

def cancel(item):
    with _LOCK:
        key = _ACTIVE.pop(id(item), None)
        if key in _CANCEL and key not in _ACTIVE.values(): _CANCEL[key].set()

def check(key):
    if _CANCEL[key].is_set(): raise CancelledError("Selection cancelled")

def release(torch, device):
    gc.collect()
    if device == "cuda": torch.cuda.empty_cache()
    elif device == "mps": torch.mps.empty_cache()

def device_for(torch):
    return os.environ.get("ARAVOLA_SAM_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def cache_dir(key):
    root = Path(os.environ.get("ARAVOLA_CACHE_DIR", str(Path.home()/".aravola"/"sam_masks")))
    return root / hashlib.sha256(repr(key).encode()).hexdigest()

def progress(item):
    try: return _PROGRESS.get(_key(item), "")
    except Exception: return ""

def _key(item):
    path = os.path.abspath(item['path'])
    st = os.stat(path)
    return (path, st.st_mtime_ns, st.st_size, item.get('type'), item.get('_sam_anchor'), tuple(item.get('_sam_box') or ()), tuple(item['_sam_point']) if item.get('_sam_point') is not None else None, os.environ.get('ARAVOLA_SAM_CHECKPOINT', 'assets/models/sam2.1_hiera_small.pt'), 'p43-high-resolution-boundary-v1:'+os.environ.get('ARAVOLA_SAM_DEVICE','auto')+':'+os.environ.get('ARAVOLA_TRACK_ENGINE','hybrid'), settings())

def _build(item, key):
    dest = cache_dir(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Only the child owns SAM tensors. Cancellation terminates the child,
    # never closes a live PyTorch generator from the editor process.
    with tempfile.TemporaryDirectory(prefix='aravola-job-') as td:
        payload = Path(td)/'job.json'
        partial = Path(td)/'partial'
        partial.mkdir()
        seed = item.get('effect_person_mask_template')
        seed_path = None
        if seed is not None:
            seed = np.asarray(seed).squeeze()
            if seed.ndim == 2 and seed.size and np.isfinite(seed).all():
                seed_path = str(Path(td)/'seed.png')
                if not cv2.imwrite(seed_path, (seed > (127 if seed.max()>1 else .5)).astype(np.uint8)*255):
                    raise IOError('Cannot write selection seed')
        payload.write_text(json.dumps({'key': key, 'item': {'type': item.get('type'), 'partial': str(partial), 'seed': seed_path, 'selected_class': item.get('effect_selected_class')}}))
        with _LOCK:
            _PARTIAL[key] = (partial, None)
        log = Path(td)/'worker.log'
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS', '2')
        env.setdefault('MKL_NUM_THREADS', '2')
        env.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        engine = 'sam2' if item.get('type') == 'image' else env.get('ARAVOLA_TRACK_ENGINE', 'hybrid')
        print(f'[TRACK-WORKER] starting engine={engine} RAM={memory_gib():.1f} GiB profile={settings()}', flush=True)
        with log.open('w') as output:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('sam_worker.py')), str(payload)], stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            print(f"[TRACK-WORKER] pid={proc.pid}", flush=True)
            last_update = None
            try:
                while proc.poll() is None:
                    check(key)
                    with log.open('rb') as reader:
                        reader.seek(max(0, log.stat().st_size-8192))
                        lines = reader.read().decode(errors='replace').splitlines()
                    updates = [line for line in lines if line.startswith('SAM2:')]
                    if updates:
                        _PROGRESS[key] = updates[-1]
                        if updates[-1] != last_update:
                            print(updates[-1], flush=True)
                            last_update = updates[-1]
                    time.sleep(.25)
                check(key)
                if proc.returncode != 0:
                    raise RuntimeError(f'SAM worker exited {proc.returncode}: '+log.read_text(errors='replace')[-2000:])
                count = json.loads((dest/'complete.json').read_text())['count']
                print(f"[TRACK-WORKER] complete: {count} frames", flush=True)
                return dest, count
            finally:
                with _LOCK:
                    _PARTIAL.pop(key, None)
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait()

def _eligible(item):
    return os.environ.get('ARAVOLA_SAM', '1') != '0' and '_sam_anchor' in item and item.get('_sam_token') == item.get('effect_selection_token')

def _prepare(item, key):
    try:
        check(key)
        dest = cache_dir(key)
        if (dest/'complete.json').is_file():
            result = dest, json.loads((dest/'complete.json').read_text())['count']
        else:
            result = _build(item, key)
        _PROGRESS[key] = 'SAM2 ready (cached masks)'
        return result
    except CancelledError:
        _PROGRESS[key] = "SAM2 cancelled"
        raise
    except Exception as exc:
        _PROGRESS[key] = f'SAM2 failed: {exc}'
        print(_PROGRESS[key], flush=True)
        raise

def eligible(item):
    return _eligible(item)

def request(item):
    if not _eligible(item): return None
    key = _key(item)
    with _LOCK:
        if _CLOSING: return None
        old = _ACTIVE.get(id(item))
        _ACTIVE[id(item)] = key
        if old != key and old in _CANCEL and old not in _ACTIVE.values(): _CANCEL[old].set()
        if key not in _JOBS or (_JOBS[key].done() and _CANCEL[key].is_set()):
            _CANCEL[key] = threading.Event()
            _PROGRESS[key] = 'SAM2 queued / preparing frames'
            snapshot = dict(item)
            seed = snapshot.get('effect_person_mask_template')
            if seed is not None: snapshot['effect_person_mask_template'] = np.asarray(seed).copy()
            _JOBS[key] = _POOL.submit(_prepare, snapshot, key)
        return _JOBS[key]

def wait_ready(item):
    job = request(item)
    if job is not None: job.result()

def get_mask(item, frame_index, shape):
    job = request(item)
    if job is None: return None
    key = _key(item)
    with _LOCK:
        if job.done():
            try: root,count=job.result()
            except Exception: return None
        elif key in _PARTIAL: root,count=_PARTIAL[key]
        else: return None
        idx=max(0,int(frame_index))
        if count is not None: idx=min(idx,count-1)
        ck=(key,idx)
        mask=_CACHE.get(ck)
        if mask is None:
            path=(root/'masks' if count is not None else root)/f'{idx:08d}.png'
            if not path.is_file(): return None
            mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if mask is None: return None
            if count is not None or mask.any():
                _CACHE[ck]=mask
        if ck in _CACHE:
            _CACHE.move_to_end(ck)
        while len(_CACHE)>min(settings()[3], 8): _CACHE.popitem(last=False)
    return cv2.resize(mask,(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
