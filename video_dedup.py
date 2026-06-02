#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
视频号去重流水线 (高性能版)
  - 人脸检测: OpenCV Haar Cascade (内置，无需下载，CPU极快)
  - 品牌检测: YOLOv5n ONNX (可选，需手动下载模型到 models/ 目录)
  - 场景跳帧: 自动跳过静止画面
  - 视频编码: libx264 ultrafast

用法:
  python video_dedup.py input.mp4
  python video_dedup.py input.mp4 --cut-brands --carousel-dir ./images
  python video_dedup.py input.mp4 --dry-run    # 仅分析
"""

import sys, os, time, random, argparse, urllib.request, threading
from pathlib import Path
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

from moviepy import VideoFileClip, concatenate_videoclips, vfx, ColorClip

# ---- 参数 ----
FACE_SCALE  = 1.1        # Haar 检测缩放
FACE_NEIGH  = 4          # 最小邻居数
FACE_MIN    = (60, 60)   # 最小人脸尺寸
BLUR_KERNEL = (65, 65)
BRAND_CONF  = 0.4
CAROUSEL_SECS = 8 * 60
CAROUSEL_SIZE = (1080, 1920)
CAROUSEL_FPS  = 15  # 图片轮播低帧率即可，减少编码量

MASHUP_TARGET_SIZE = (1080, 1920)
MASHUP_TARGET_FPS  = 30

# ---- 编码器检测 ----
_HW_ENCODER = None  # 缓存检测结果
_progress_hook = None  # 外部进度回调：callable(pct) 或 None

def detect_hw_encoder():
    """检测可用的硬件编码器，返回 codec 名称或 None"""
    global _HW_ENCODER
    if _HW_ENCODER is not None:
        return _HW_ENCODER
    try:
        from moviepy import config
        import subprocess
        # 先检测实际 GPU
        gpu = ''
        try:
            r = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'],
                             capture_output=True, text=True, timeout=5)
            gpu = r.stdout.lower()
        except Exception:
            pass

        result = subprocess.run(
            [config.FFMPEG_BINARY, '-encoders'],
            capture_output=True, text=True, timeout=5
        )
        encoders = result.stdout
        # 首选 Windows Media Foundation（无需特殊驱动）
        if 'h264_mf' in encoders:
            _HW_ENCODER = 'h264_mf'
        # 根据 GPU 选择专用编码器
        elif 'nvidia' in gpu and 'h264_nvenc' in encoders:
            _HW_ENCODER = 'h264_nvenc'
        elif ('amd' in gpu or 'radeon' in gpu) and 'h264_amf' in encoders:
            _HW_ENCODER = 'h264_amf'
        elif 'intel' in gpu and 'h264_qsv' in encoders:
            _HW_ENCODER = 'h264_qsv'
        # 回退
        elif 'h264_nvenc' in encoders:
            _HW_ENCODER = 'h264_nvenc'
        elif 'h264_amf' in encoders:
            _HW_ENCODER = 'h264_amf'
        elif 'h264_qsv' in encoders:
            _HW_ENCODER = 'h264_qsv'
        else:
            _HW_ENCODER = None
    except Exception:
        _HW_ENCODER = None
    if _HW_ENCODER:
        print(f"  [硬件编码] 检测到 {_HW_ENCODER}")
    else:
        print("  [硬件编码] 无可用硬件编码器，回退 x264")
    return _HW_ENCODER


def _hw_write_videofile(clip, filename, fps, codec, bitrate="10M", audio_codec="aac"):
    """硬件编码写入：跳过 moviepy 默认的 -preset 参数（AMF/NVENC 不支持）"""
    from moviepy import config
    import subprocess as sp
    import tempfile
    import wave

    has_audio = clip.audio is not None

    cmd = [
        config.FFMPEG_BINARY, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{clip.w}x{clip.h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
    ]

    audio_temp = None
    if has_audio:
        try:
            audio_temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio_temp.close()
            audio_clip = clip.audio
            afps = int(audio_clip.fps)
            nch = audio_clip.nchannels
            wf = wave.open(audio_temp.name, 'w')
            wf.setnchannels(nch)
            wf.setsampwidth(2)
            wf.setframerate(afps)
            chunk_size = afps
            for chunk in audio_clip.iter_chunks(chunksize=chunk_size, fps=afps, quantize=True):
                wf.writeframes(chunk.tobytes())
            wf.close()
            cmd += ["-i", audio_temp.name]
        except Exception:
            # 子片段音频提取可能失败（moviepy AudioFileClip 的 ffmpeg 子进程不稳定）
            has_audio = False
            if audio_temp:
                try:
                    os.unlink(audio_temp.name)
                except Exception:
                    pass
                audio_temp = None

    cmd += [
        "-c:v", codec,
        "-b:v", bitrate,
        "-pix_fmt", "yuv420p",
    ]

    if has_audio:
        cmd += ["-c:a", audio_codec, "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-an"]

    cmd.append(filename)

    # stderr 写入临时文件，避免 PIPE 缓冲区满导致 ffmpeg 阻塞
    stderr_temp = tempfile.NamedTemporaryFile(suffix=".log", delete=False)
    stderr_temp.close()
    stderr_target = open(stderr_temp.name, "wb")
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.DEVNULL, stderr=stderr_target)
    total_frames = int(clip.duration * fps)
    report_every = max(1, total_frames // 10) if total_frames > 0 else 1
    try:
        for i, frame in enumerate(clip.iter_frames(fps=fps, dtype="uint8")):
            proc.stdin.write(frame.tobytes())
            if _progress_hook and i % report_every == 0:
                pct = min(i / total_frames, 1.0) if total_frames > 0 else 0
                try:
                    _progress_hook(pct)
                except Exception:
                    pass
    except BrokenPipeError:
        pass
    proc.stdin.close()
    proc.wait()
    stderr_target.close()

    if audio_temp:
        try:
            os.unlink(audio_temp.name)
        except OSError:
            pass

    if proc.returncode != 0:
        try:
            with open(stderr_temp.name, "r", errors="replace") as f:
                err = f.read()
        except Exception:
            err = "(无法读取日志)"
        os.unlink(stderr_temp.name)
        raise OSError(f"FFmpeg 错误 (code={proc.returncode}):\n{err[-500:]}")
    os.unlink(stderr_temp.name)


def _encoder_args(use_hw=True):
    """返回 (hw_codec, ffmpeg_params) 或 (None, dict)"""
    hw = detect_hw_encoder() if use_hw else None
    if hw:
        return hw, {'bitrate': '10M', 'audio_codec': 'aac'}
    else:
        return None, {
            'codec': 'libx264',
            'audio_codec': 'aac',
            'preset': 'ultrafast',
            'ffmpeg_params': ['-crf', '23'],
        }

# 品牌包装 COCO 类 (基于 COCO 2017 80类)
BRAND_IDS = {
    39: "瓶子", 40: "酒杯", 41: "杯子", 44: "勺子",
    45: "碗", 47: "苹果", 48: "三明治", 49: "橙子",
    52: "热狗", 53: "披萨", 54: "甜甜圈", 55: "蛋糕",
    73: "书本", 75: "花瓶", 77: "玩具熊",
}


# ---- 工具 ----
def model_dir():
    d = Path(__file__).parent / "models"
    d.mkdir(exist_ok=True)
    return str(d)


def download_once(url, dest, label):
    if os.path.exists(dest):
        return True
    print(f"  [下载] {label} ...", end=" ", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
        print("OK")
        return True
    except Exception as e:
        print(f"失败 ({e})")
        if os.path.exists(dest):
            os.remove(dest)
        return False


# ---- 1. 人脸处理器 (Haar Cascade, 超快) ----
class FaceProcessor:
    DETECT_H = 270  # 检测用缩略图高度（速度>500fps，仍能可靠检测人脸）

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(self, frame):
        """在缩略图上检测人脸，返回原图坐标 [(x,y,w,h), ...]"""
        h, w = frame.shape[:2]
        scale = self.DETECT_H / h
        small = cv2.resize(frame, (int(w * scale), self.DETECT_H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, FACE_SCALE, FACE_NEIGH, minSize=FACE_MIN
        )
        # 坐标还原到原图尺寸
        return [(int(x / scale), int(y / scale),
                 int(fw / scale), int(fh / scale)) for x, y, fw, fh in faces]

    def blur(self, frame):
        faces = self.detect(frame)
        for x, y, w, h in faces:
            pad = int(w * 0.15)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
            roi = frame[y1:y2, x1:x2]
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, BLUR_KERNEL, 30)
        return frame, len(faces)

    def has_face(self, frame):
        return len(self.detect(frame)) > 0


# ---- 2. 品牌处理器 (YOLO ONNX, 可选) ----
class BrandProcessor:
    YOLO_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"
    _model_path = None
    _backend = None       # 类级缓存：最佳后端
    _target = None        # 类级缓存：最佳目标
    _detect_lock = None   # 类级锁：GPU 检测只执行一次

    def __init__(self):
        # 首次初始化：确定模型路径和最佳后端（类级共享）
        if BrandProcessor._detect_lock is None:
            BrandProcessor._detect_lock = threading.Lock()

        with BrandProcessor._detect_lock:
            if BrandProcessor._model_path is None:
                m = model_dir()
                BrandProcessor._model_path = os.path.join(m, "yolov5n.onnx")

                if not os.path.exists(BrandProcessor._model_path):
                    print("  [提示] YOLOv5 模型未下载，品牌检测不可用")
                    print(f"  手动下载: {self.YOLO_URL}")
                    print(f"  放到: {BrandProcessor._model_path}")
                    BrandProcessor._backend = cv2.dnn.DNN_BACKEND_OPENCV
                    BrandProcessor._target = cv2.dnn.DNN_TARGET_CPU
                    self.net = None
                    return

                # 首次：探测最佳后端（仅执行一次）
                probe = cv2.dnn.readNetFromONNX(BrandProcessor._model_path.encode("mbcs"))
                backend_targets = [
                    ("CUDA", cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA),
                    ("CPU", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU),
                ]
                for name, backend, target in backend_targets:
                    probe.setPreferableBackend(backend)
                    probe.setPreferableTarget(target)
                    try:
                        dummy = np.random.randn(1, 3, 640, 640).astype(np.float32) * 0.1
                        probe.setInput(dummy)
                        probe.forward()
                        BrandProcessor._backend = backend
                        BrandProcessor._target = target
                        print(f"  [品牌检测] YOLOv5n 已加载 ({name})")
                        break
                    except Exception:
                        continue

        # 每个实例加载自己的 Net（线程安全，每线程独立推理）
        self.model_path = BrandProcessor._model_path
        self.input_size = (640, 640)
        if BrandProcessor._backend is not None:
            try:
                self.net = cv2.dnn.readNetFromONNX(self.model_path.encode("mbcs"))
                self.net.setPreferableBackend(BrandProcessor._backend)
                self.net.setPreferableTarget(BrandProcessor._target)
            except Exception as e:
                print(f"  [品牌检测] 加载失败: {e}")
                self.net = None
        else:
            self.net = None

    def detect(self, frame):
        if self.net is None:
            return []

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, self.input_size, swapRB=True, crop=False
        )
        self.net.setInput(blob)
        try:
            outs = self.net.forward()
        except Exception:
            # GPU 推理失败（如 OpenCL 驱动不兼容），自动回退 CPU
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            outs = self.net.forward()

        if isinstance(outs, (list, tuple)):
            outs = outs[0]
        outs = np.squeeze(outs)
        if outs.ndim == 1:
            return []

        # 过滤包含 NaN/Inf 的行（部分 ONNX 运行时可能产生无效值）
        outs = outs[np.isfinite(outs).all(axis=1)]
        if outs.shape[0] == 0:
            return []

        # 向量化后处理：剩余候选框 -> Numpy 批量过滤
        obj_conf = outs[:, 4]
        class_scores = outs[:, 5:]
        best_cls = class_scores.argmax(axis=1)
        with np.errstate(over='ignore', invalid='ignore'):
            conf = obj_conf * class_scores.max(axis=1)
            conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)

        brand_cls_list = list(BRAND_IDS.keys())
        mask = (conf >= BRAND_CONF) & np.isin(best_cls, brand_cls_list)
        indices = np.where(mask)[0]
        if len(indices) == 0:
            return []

        dets = outs[indices]
        cx_vals = dets[:, 0]
        cy_vals = dets[:, 1]
        bw_vals = dets[:, 2]
        bh_vals = dets[:, 3]

        scale_x = w / self.input_size[0]
        scale_y = h / self.input_size[1]
        with np.errstate(invalid='ignore'):
            x1 = np.clip(((cx_vals - bw_vals / 2) * scale_x), 0, w).astype(int)
            y1 = np.clip(((cy_vals - bh_vals / 2) * scale_y), 0, h).astype(int)
            x2 = np.clip(((cx_vals + bw_vals / 2) * scale_x), 0, w).astype(int)
            y2 = np.clip(((cy_vals + bh_vals / 2) * scale_y), 0, h).astype(int)

        brands = []
        for i in range(len(indices)):
            if x2[i] > x1[i] and y2[i] > y1[i]:
                brands.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]),
                              BRAND_IDS[int(best_cls[indices[i]])], float(conf[indices[i]])))
        return self._nms(brands)

    def _nms(self, boxes):
        if len(boxes) <= 1:
            return boxes
        boxes = sorted(boxes, key=lambda b: b[5], reverse=True)
        keep = []
        while boxes:
            keep.append(boxes.pop(0))
            boxes = [b for b in boxes if self._iou(keep[-1], b) < 0.5]
        return keep

    def _iou(self, a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter + 1e-6)

    def has_brand(self, frame):
        return len(self.detect(frame)) > 0


# ---- 3. 场景跳帧 ----
class SceneSkip:
    def __init__(self, threshold=10.0):
        self.thresh = threshold
        self.prev = None

    def changed(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))
        if self.prev is None:
            self.prev = small
            return True
        diff = cv2.absdiff(self.prev, small)
        score = np.mean(diff)
        self.prev = small
        return score > self.thresh


# ---- 4. 分析器 ----
class Analyzer:
    def __init__(self, path, face_proc=None, brand_proc=None):
        self.path = path
        self.face = face_proc
        self.brand = brand_proc
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def run(self, sample=10, use_scene=True, verbose=True):
        dur = self.n / self.fps
        mode = "场景跳帧" if use_scene else "跳帧采样"
        if verbose:
            print(f"  [视频] {self.w}x{self.h} {self.n}帧 {dur:.1f}s {self.fps:.1f}fps")
            print(f"  [分析] 每{sample}帧采样" + (" + 场景跳帧" if use_scene else f" ({mode})"))

        skip = SceneSkip() if use_scene else None
        labels = []  # [(ts, has_face, has_brand)]
        idx, scanned = 0, 0
        t0 = time.perf_counter()

        if skip:
            # 场景跳帧模式：逐帧读取（需要比较帧间差异）
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                doit = (idx % sample == 0)
                if doit:
                    doit = skip.changed(frame)
                if doit:
                    ts = idx / self.fps
                    hf = self.face.has_face(frame) if self.face else False
                    hb = self.brand.has_brand(frame) if self.brand else False
                    labels.append((ts, hf, hb))
                    scanned += 1
                idx += 1
                if verbose and idx % (sample * 200) == 0:
                    pct = idx / self.n * 100
                    dt = time.perf_counter() - t0
                    eta = dt / max(pct, 1) * (100 - pct)
                    rate = scanned / dt if dt > 0 else 0
                    print(f"\r  [{pct:.0f}%] {scanned}帧 | {rate:.0f}帧/s | 剩余~{eta:.0f}s",
                          end="", flush=True)
        else:
            # 跳帧模式：直接跳到采样帧，不解码中间帧
            target_frames = list(range(0, self.n, sample))
            n_targets = len(target_frames)
            for i, idx in enumerate(target_frames):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = self.cap.read()
                if not ret:
                    break
                ts = idx / self.fps
                hf = self.face.has_face(frame) if self.face else False
                hb = self.brand.has_brand(frame) if self.brand else False
                labels.append((ts, hf, hb))
                scanned += 1
                if verbose and i % max(1, n_targets // 10) == 0:
                    pct = (i + 1) / n_targets * 100
                    dt = time.perf_counter() - t0
                    rate = scanned / dt if dt > 0 else 0
                    print(f"\r  [{pct:.0f}%] {scanned}/{n_targets}帧 | {rate:.0f}帧/s",
                          end="", flush=True)

        self.cap.release()
        dt = time.perf_counter() - t0
        speedup = ""
        if not use_scene:
            would_scan = self.n // sample
            speedup = f" (跳过{self.n - would_scan}帧解码)"
        if verbose:
            print(f"\r  [完成] {scanned}帧 用时{dt:.1f}s ({scanned/dt:.0f}帧/s){speedup}")

        # 构建人脸区间（用于渲染阶段跳过无人脸的帧）
        face_intervals = self._build_intervals(labels, key=lambda t: t[1], margin=sample / self.fps)

        good, bad = self._segments(labels)
        return good, bad, {
            "total": dur,
            "good": sum(e - s for s, e in good),
            "bad": sum(e - s for s, e, _ in bad),
            "face_sec": sum(e - s for s, e, t in bad if "face" in t),
            "brand_sec": sum(e - s for s, e, t in bad if "brand" in t),
            "n_good": len(good), "n_bad": len(bad),
            "scanned": scanned, "time": dt,
            "rate": scanned / dt if dt > 0 else 0,
            "face_intervals": face_intervals,
        }

    @staticmethod
    def _build_intervals(labels, key, margin=0.0):
        """从标签列表中构建区间（连续相同 key 的帧合并为一个区间）"""
        intervals = []
        in_interval = False
        start = 0.0
        sample_each = margin  # 每个采样点的覆盖半径
        for i, (ts, *rest) in enumerate(labels):
            nxt = labels[i + 1][0] if i + 1 < len(labels) else None
            if key((ts, *rest)):
                if not in_interval:
                    start = max(0, ts - sample_each)
                    in_interval = True
            else:
                if in_interval:
                    end = ts + sample_each
                    if nxt is not None:
                        end = min(end, nxt)
                    intervals.append((start, end))
                    in_interval = False
        if in_interval:
            intervals.append((start, labels[-1][0] + sample_each * 2))
        return intervals

    def _segments(self, labels):
        good, bad = [], []

        def reason(hf, hb):
            r = []
            if hf and self.face:
                r.append("face")
            if hb and self.brand:
                r.append("brand")
            return r

        if not labels:
            return [(0, self.n / self.fps)], []

        in_bad, start, why = False, 0, None
        for i, (ts, hf, hb) in enumerate(labels):
            r = reason(hf, hb)
            nxt = labels[i + 1][0] if i + 1 < len(labels) else self.n / self.fps
            if r:
                if not in_bad:
                    start, in_bad, why = ts, True, "+".join(r)
            else:
                if in_bad:
                    bad.append((start, ts, why))
                    in_bad, why = False, None
        if in_bad:
            bad.append((start, self.n / self.fps, why))

        s = 0.0
        for bs, be, _ in sorted(bad, key=lambda x: x[0]):
            if bs > s + 0.05:
                good.append((s, bs))
            s = be
        if s < self.n / self.fps - 0.05:
            good.append((s, self.n / self.fps))
        return good, bad


# ---- 5. 混剪生成器 ----
class MashupGenerator:
    """多视频混剪生成器

    两阶段流水线:
      1. 分析: 对每个源视频运行 Analyzer，缓存所有 good segments
      2. 生成: 基于缓存的 segments，用多种策略生成 N 个排列方案并渲染
    """

    def __init__(self, input_dir, face_proc=None, brand_proc=None,
                 target_size=MASHUP_TARGET_SIZE, target_fps=MASHUP_TARGET_FPS):
        self.input_dir = Path(input_dir)
        self.face_proc = face_proc
        self.brand_proc = brand_proc
        self.target_size = target_size
        self.target_fps = target_fps
        self.videos = []        # [{path, stem, w, h, fps, n, dur}]
        self.segments = []      # [{source, stem, start, end, dur}]
        self.stats = {}         # per-video stats keyed by path
        self._clip_cache = {}   # 跨 render_plan 复用的 VideoFileClip
        self._carousel_cache = None  # 跨 render_plan 复用的轮播 clip
        self._use_hw = True     # 是否使用硬件编码

    # ---- 扫描 ----
    def scan(self):
        """扫描输入目录，收集所有视频文件的元数据"""
        EXTS = {'.mp4', '.avi', '.mov', '.webm', '.mkv'}
        files = sorted([
            p for p in Path(self.input_dir).iterdir()
            if p.suffix.lower() in EXTS and p.is_file()
        ])
        if len(files) < 2:
            raise ValueError(f"需要至少2个视频，在 {self.input_dir} 中找到 {len(files)} 个")

        print(f"\n  [扫描] {len(files)} 个视频:")
        for f in files:
            cap = cv2.VideoCapture(str(f))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            dur = n / fps if fps > 0 else 0
            self.videos.append({
                'path': str(f), 'stem': f.stem,
                'w': w, 'h': h, 'fps': fps, 'n': n, 'dur': dur,
            })
            ar = w / h if h > 0 else 0
            ar_warn = ""
            if abs(ar - 9/16) > 0.05:
                ar_warn = " [WARN] 非9:16竖屏，将被拉伸"
            print(f"    {f.name}: {w}x{h} {dur:.1f}s {fps:.0f}fps{ar_warn}")
        return [v['path'] for v in self.videos]

    # ---- 分析 ----
    def _analyze_one(self, v, sample, use_scene):
        """分析单个视频（可并行调用），每线程创建独立处理器避免锁竞争"""
        fp = FaceProcessor() if self.face_proc else None
        bp = BrandProcessor() if self.brand_proc else None
        a = Analyzer(v['path'], fp, bp)
        good, bad, stats = a.run(sample, use_scene, verbose=False)
        return v['path'], {'good': good, 'bad': bad, 'stats': stats}

    def analyze_all(self, sample=5, use_scene=True, workers=None):
        """对每个视频运行 Analyzer，收集所有 good segments

        Args:
            workers: 并行线程数，默认 min(4, len(videos))，设为 1 则为串行
        """
        if workers is None:
            workers = min(4, len(self.videos))

        all_good_dur = 0.0
        all_total_dur = 0.0
        skipped = 0
        completed = 0
        n = len(self.videos)

        if workers > 1 and n > 1:
            print(f"\n  [并行分析] {n} 个视频 x {workers} 线程")
            t_par = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(self._analyze_one, v, sample, use_scene): v
                          for v in self.videos}
                for future in as_completed(futures):
                    v = futures[future]
                    try:
                        path, result = future.result()
                        completed += 1
                        dt = result['stats']['time']
                        n_good = len(result['good'])
                        print(f"  [{completed}/{n}] {v['stem']}: {n_good}段 用时{dt:.1f}s")
                    except Exception as e:
                        completed += 1
                        print(f"  [{completed}/{n}] {v['stem']}: 失败 ({e})")
                        skipped += 1
                        continue

                    self.stats[path] = result
                    all_total_dur += result['stats']['total']
                    good = result['good']
                    n_segs = 0
                    for s, e in good:
                        dur = e - s
                        if dur >= 0.3:
                            self.segments.append({
                                'source': v['path'],
                                'stem': v['stem'],
                                'start': max(0, s),
                                'end': min(e, v['dur'] - 0.02),
                                'dur': dur,
                            })
                            all_good_dur += dur
                            n_segs += 1
                    if n_segs == 0:
                        skipped += 1

            dt_par = time.perf_counter() - t_par
            # 计算等效串行时间（所有视频分析耗时之和）
            serial_time = sum(self.stats.get(v['path'], {}).get('stats', {}).get('time', 0)
                            for v in self.videos)
            print(f"  并行完成: {dt_par:.1f}s (等效串行 {serial_time:.0f}s, "
                  f"加速 {serial_time/dt_par:.1f}x)")
        else:
            for v in self.videos:
                print(f"\n  [分析] {v['stem']}")
                a = Analyzer(v['path'], self.face_proc, self.brand_proc)
                good, bad, stats = a.run(sample, use_scene)
                self.stats[v['path']] = {'good': good, 'bad': bad, 'stats': stats}
                all_total_dur += stats['total']

                n_segs = 0
                for s, e in good:
                    dur = e - s
                    if dur >= 0.3:
                        self.segments.append({
                            'source': v['path'],
                            'stem': v['stem'],
                            'start': max(0, s),
                            'end': min(e, v['dur'] - 0.02),
                            'dur': dur,
                        })
                        all_good_dur += dur
                        n_segs += 1
                if n_segs == 0:
                    skipped += 1

        if len(self.videos) - skipped < 2:
            raise ValueError(
                f"可用视频不足: {len(self.videos)} 个视频中 {skipped} 个无可用片段"
            )
        if len(self.segments) < 2:
            raise ValueError(
                f"可用片段不足: 共 {len(self.segments)} 段, 总时长 {all_good_dur:.1f}s"
            )

        print(f"\n  [混剪分析] {len(self.videos)} 源, {len(self.segments)} 可用片段, "
              f"{all_good_dur:.1f}s / {all_total_dur:.1f}s "
              f"({all_good_dur/all_total_dur*100:.0f}%)")
        self._print_summary()
        return all_good_dur, all_total_dur

    def _print_summary(self):
        print()
        print("  " + "=" * 58)
        print(f"  {'来源视频':<24s} {'时长':>6s}  {'可用段':>5s}  {'可用时长':>7s}")
        print("  " + "-" * 58)
        for v in self.videos:
            st = self.stats.get(v['path'], {})
            stats = st.get('stats', {})
            good = st.get('good', [])
            n_good = len(good)
            good_dur = sum(e - s for s, e in good)
            print(f"  {v['stem']:<24s} {v['dur']:>5.0f}s  {n_good:>5d}段  {good_dur:>6.0f}s")
        print("  " + "=" * 58)

    # ---- 排列策略 ----
    def generate_plans(self, count=8, min_dur=15, max_dur=180):
        """生成多种排列方案

        策略分配:
          全量混排: 1   — 所有片段随机打乱
          源轮询:   1-2 — 按来源轮流取片段
          随机子集: 2-N — 随机取60-80%片段打乱
          时长目标: 0-3 — 填满30s/60s/90s
          长度过滤: 0-2 — 仅长/短片段
        """
        if count < 1:
            count = 1

        strategies = [('full', 0)]

        # count=1 时用短时长目标策略，避免生成超长视频
        if count == 1:
            target = min(max_dur, sum(s['dur'] for s in self.segments))
            strategies = [('target', target)]
        elif count <= 2:
            strategies += [('subset', i) for i in range(count - 1)]
        elif count <= 4:
            n_rr = 1
            n_subs = max(1, count - 2)
            strategies += [('roundrobin', i) for i in range(n_rr)]
            strategies += [('subset', i) for i in range(n_subs)]
        else:
            n_rr = max(1, int(count * 0.2))
            n_subs = max(2, count - 1 - n_rr - min(3, count - 1 - n_rr))
            n_targets = min(3, count - 1 - n_rr - n_subs)
            n_filter = max(0, count - 1 - n_rr - n_subs - n_targets)
            strategies += [('roundrobin', i) for i in range(n_rr)]
            strategies += [('subset', i) for i in range(n_subs)]
            strategies += [('target', 30), ('target', 60), ('target', 90)][:n_targets]
            strategies += [('filter', 'long'), ('filter', 'short')][:n_filter]

        plans = []
        used = set()
        for stype, param in strategies:
            plan = None
            for attempt in range(20):
                seed = random.randint(0, 10**9)
                key = (stype, str(param), seed)
                if key in used:
                    continue
                used.add(key)

                if stype == 'full':
                    plan = self._shuffle_plan(self.segments, seed)
                elif stype == 'roundrobin':
                    plan = self._round_robin_plan(self.segments, seed)
                elif stype == 'subset':
                    plan = self._subset_plan(self.segments, seed)
                elif stype == 'target':
                    plan = self._target_plan(self.segments, seed, param)
                elif stype == 'filter':
                    plan = self._filter_plan(self.segments, seed, param)

                if plan and len(plan) >= 2 and sum(s['dur'] for s in plan) >= min_dur:
                    break
                plan = None

            if plan is None:
                plan = self._subset_plan(self.segments, random.randint(0, 10**9))
                if not plan or len(plan) < 2:
                    continue
            plans.append(plan)

        print(f"\n  [方案] 生成 {len(plans)} 个排列方案:")
        for i, p in enumerate(plans):
            n_src = len(set(s['source'] for s in p))
            td = sum(s['dur'] for s in p)
            print(f"    {i+1}. {len(p)}段 {n_src}源 {td:.0f}s")
        return plans

    def _shuffle_plan(self, segments, seed):
        rng = random.Random(seed)
        plan = list(segments)
        rng.shuffle(plan)
        return plan

    def _round_robin_plan(self, segments, seed):
        rng = random.Random(seed)
        by_src = defaultdict(list)
        for s in segments:
            by_src[s['source']].append(s)
        srcs = list(by_src.keys())
        rng.shuffle(srcs)
        for k in by_src:
            rng.shuffle(by_src[k])
        plan = []
        idxs = {k: 0 for k in by_src}
        while True:
            added = False
            for src in srcs:
                if idxs[src] < len(by_src[src]):
                    plan.append(by_src[src][idxs[src]])
                    idxs[src] += 1
                    added = True
            if not added:
                break
        return plan

    def _subset_plan(self, segments, seed):
        rng = random.Random(seed)
        frac = rng.uniform(0.6, 0.8)
        n = max(3, int(len(segments) * frac))
        plan = rng.sample(segments, min(n, len(segments)))
        rng.shuffle(plan)
        return plan

    def _target_plan(self, segments, seed, target_dur):
        rng = random.Random(seed)
        available = list(segments)
        rng.shuffle(available)
        plan, total = [], 0.0
        for s in available:
            if total >= target_dur * 1.1:
                break
            plan.append(s)
            total += s['dur']
        rng.shuffle(plan)
        return plan

    def _filter_plan(self, segments, seed, mode):
        rng = random.Random(seed)
        if mode == 'long':
            pool = [s for s in segments if s['dur'] >= 5.0]
        else:
            pool = [s for s in segments if s['dur'] < 5.0]
        if len(pool) < 2:
            pool = list(segments)
        rng.shuffle(pool)
        return pool

    # ---- 渲染 ----
    def render_plan(self, plan, output_path, blur_faces=True, carousel_dir=None, carousel_audio=None):
        """渲染单个混剪方案到输出文件"""
        if not plan:
            return None

        total_dur = sum(s['dur'] for s in plan)
        print(f"  [渲染] {Path(output_path).name} ({len(plan)}段 {total_dur:.0f}s)")

        # 按来源分组，减少 VideoFileClip 打开次数
        by_source = defaultdict(list)
        for i, seg in enumerate(plan):
            by_source[seg['source']].append((i, seg))

        indexed_clips = {}
        try:
            for src_path, segs in by_source.items():
                if src_path in self._clip_cache:
                    source_clip = self._clip_cache[src_path]
                else:
                    try:
                        source_clip = VideoFileClip(src_path)
                        self._clip_cache[src_path] = source_clip
                        print(f"    打开: {Path(src_path).name}")
                    except Exception as e:
                        print(f"    警告: 无法打开 {Path(src_path).name}: {e}")
                        continue

                src_dur = source_clip.duration
                # 从分析结果获取人脸区间（None=无分析数据需保守打码, []=确无人脸可跳过）
                src_face_intervals = None
                if blur_faces and src_path in self.stats:
                    src_face_intervals = self.stats[src_path].get('face_intervals', None)
                for plan_idx, seg in segs:
                    s, e = max(0, seg['start']), min(seg['end'], src_dur - 0.02)
                    if e <= s + 0.05:
                        continue
                    # 检查子片段是否与人脸区间有重叠
                    if src_face_intervals is None:
                        seg_has_face = True   # 无分析数据，保守打码
                    elif not src_face_intervals:
                        seg_has_face = False  # 确无人脸，跳过
                    else:
                        seg_has_face = any(s < fe and e > fs for fs, fe in src_face_intervals)
                    c = source_clip.subclipped(s, e)
                    c = c.image_transform(self._make_normalizer(seg_has_face))
                    indexed_clips[plan_idx] = c

            clips = [indexed_clips[i] for i in sorted(indexed_clips.keys())]
            if len(clips) < 2:
                print(f"    跳过: 有效片段不足 ({len(clips)}个)")
                return None

            # 追加图片轮播（缓存复用）
            if carousel_dir and os.path.isdir(carousel_dir):
                try:
                    if self._carousel_cache is None:
                        car = make_carousel(carousel_dir, target_size=self.target_size,
                                           target_fps=self.target_fps, audio_path=carousel_audio)
                        self._carousel_cache = car
                        print(f"    生成轮播 {car.duration:.0f}s (缓存)")
                    else:
                        car = self._carousel_cache
                        print(f"    复用缓存轮播 {car.duration:.0f}s")
                    clips.append(car)
                except Exception as e:
                    print(f"    轮播生成失败: {e}")

            final = concatenate_videoclips(clips, method="chain")
            t0 = time.perf_counter()
            hw_codec, enc = _encoder_args(self._use_hw)
            if hw_codec:
                _hw_write_videofile(final, output_path, fps=self.target_fps,
                                   codec=hw_codec, **enc)
            else:
                final.write_videofile(output_path, fps=self.target_fps, logger=None, **enc)
            dt = time.perf_counter() - t0
            size_mb = os.path.getsize(output_path) / 1024 / 1024
            print(f"    {dt:.0f}s {size_mb:.1f}MB ({final.duration/dt:.1f}x 实时)")
            return output_path
        finally:
            pass  # 缓存的 clips 在 _close_cache() 中统一释放

    def _make_normalizer(self, blur_faces):
        """生成 image_transform 用的帧归一化函数"""
        face_proc = self.face_proc
        target_size = self.target_size

        if blur_faces and face_proc:
            def _normalize(frame):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                bgr, _ = face_proc.blur(bgr)
                bgr = cv2.resize(bgr, target_size, interpolation=cv2.INTER_LINEAR)
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            def _normalize(frame):
                return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)

        return _normalize

    def _close_cache(self):
        """释放所有缓存的 VideoFileClip"""
        for src, clip in self._clip_cache.items():
            try:
                clip.close()
            except Exception:
                pass
        self._clip_cache.clear()

    # ---- 完整流水线 ----
    def run(self, output_dir, count=8, blur_faces=True, min_dur=15, max_dur=180,
            sample=5, use_scene=True, capcut=False, dry_run=False,
            carousel_dir=None, carousel_audio=None):
        """执行完整混剪流水线"""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        t_all = time.perf_counter()

        # Phase 1: 扫描 + 分析
        self.scan()
        self.analyze_all(sample=sample, use_scene=use_scene)

        if dry_run:
            print(f"\n  [仅分析模式] 跳过渲染")
            self.generate_plans(count, min_dur, max_dur)
            return []

        # Phase 2: 生成方案 + 渲染（串行，VideoFileClip 不支持多线程并发读取）
        plans = self.generate_plans(count, min_dur, max_dur)
        total = len(plans)
        outputs = []

        for i, plan in enumerate(plans):
            fname = f"mashup_{i + 1:02d}.mp4"
            opath = str(out / fname)
            print(f"\n  [{i + 1}/{total}] {fname}")
            result = self.render_plan(plan, opath, blur_faces,
                                      carousel_dir=carousel_dir, carousel_audio=carousel_audio)
            if result:
                outputs.append(result)
                if capcut:
                    export_to_capcut(result)

        dt = time.perf_counter() - t_all
        print(f"\n  [混剪完成] {len(outputs)} 个输出, 总耗时 {dt:.0f}s ({dt/60:.1f}分钟)")
        self._close_cache()
        return outputs


# ---- 6. 渲染 ----
def render_video(path, keep, output, face_proc=None, carousel_dir=None,
                 target_size=None, target_fps=None, carousel_audio=None, use_hw=True):
    def _blur_faces(frame):
        """对 moviepy RGB 帧进行人脸模糊（转换为 BGR 供 OpenCV 处理）"""
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        blurred, n = face_proc.blur(bgr)
        return cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)

    def _normalize(frame):
        """归一化帧: resize 到 target_size（直接在 RGB 空间 resize，避免不必要的色域转换）"""
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)

    print(f"  [拼接] {len(keep)} 个片段" + (" + 人脸模糊" if face_proc else ""))
    video = VideoFileClip(path)
    dur = video.duration
    eps = 0.02
    out_fps = target_fps or int(video.fps)

    clips = []
    for s, e in keep:
        s = max(0, s)
        e = min(e, dur - eps)
        if e > s + 0.05:
            c = video.subclipped(s, e)
            if face_proc and target_size:
                # 合并: 人脸模糊 + 缩放
                def _blur_and_resize(f, _bf=_blur_faces, _n=_normalize):
                    return _n(_bf(f))
                c = c.image_transform(_blur_and_resize)
            elif face_proc:
                c = c.image_transform(_blur_faces)
            elif target_size:
                c = c.image_transform(_normalize)
            clips.append(c)
    final = concatenate_videoclips(clips) if clips else video

    if carousel_dir and os.path.isdir(carousel_dir):
        print(f"  [轮播] {CAROUSEL_SECS}s...")
        car = make_carousel(carousel_dir, target_size=video.size, target_fps=int(video.fps), audio_path=carousel_audio)
        final = concatenate_videoclips([final, car])

    print(f"  [编码] {final.duration:.0f}s -> {output}")
    t0 = time.perf_counter()
    hw_codec, enc = _encoder_args(use_hw=use_hw)
    if hw_codec:
        _hw_write_videofile(final, output, fps=out_fps, codec=hw_codec, **enc)
    else:
        final.write_videofile(output, fps=out_fps, logger=None, **enc)
    dt = time.perf_counter() - t0
    print(f"  [编码] {dt:.0f}s ({final.duration/dt:.1f}x 实时)")
    video.close()
    return output


def export_segments(path, keep, output_dir, face_proc=None,
                    use_hw=True, min_dur=0.5):
    """将干净片段导出为独立 MP4 文件（不拼接）

    Args:
        path: 输入视频路径
        keep: [(start, end), ...] 片段列表
        output_dir: 输出目录
        face_proc: 人脸处理器，非 None 时对片段执行人脸模糊
        use_hw: 是否使用硬件编码
        min_dur: 最小时长阈值（秒），跳过更短的片段

    Returns:
        list[str]: 导出文件路径列表
    """
    if not keep:
        return []

    os.makedirs(output_dir, exist_ok=True)
    stem = Path(path).stem
    video = VideoFileClip(path)
    dur = video.duration
    eps = 0.02
    out_fps = int(video.fps)
    hw_codec, enc = _encoder_args(use_hw=use_hw)

    out_paths = []

    try:
        for idx, (s, e) in enumerate(keep, start=1):
            s = max(0, s)
            e = min(e, dur - eps)
            seg_dur = e - s
            if seg_dur < min_dur:
                continue

            out_path = os.path.join(output_dir, f"{stem}_seg{idx:03d}.mp4")
            clip = video.subclipped(s, e)

            if face_proc:
                def _blur(frame):
                    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    blurred, _ = face_proc.blur(bgr)
                    return cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
                clip = clip.image_transform(_blur)

            print(f"  [片段 {idx:03d}] {seg_dur:.1f}s -> {out_path}")
            t0 = time.perf_counter()
            if hw_codec:
                _hw_write_videofile(clip, out_path, fps=out_fps, codec=hw_codec, **enc)
            else:
                clip.write_videofile(out_path, fps=out_fps, logger=None, **enc)
            dt = time.perf_counter() - t0
            size_mb = os.path.getsize(out_path) / 1024 / 1024
            print(f"    {dt:.0f}s {size_mb:.1f}MB ({seg_dur/dt:.1f}x 实时)")

            out_paths.append(out_path)
            clip.close()
    finally:
        video.close()

    return out_paths


# ---- 6. 轮播 (moviepy VideoClip + Ken Burns 缓慢缩放) ----
def make_carousel(img_dir, target_size=None, target_fps=None, audio_path=None):
    """使用 FFmpeg zoompan 生成图片轮播（Ken Burns 特效），支持 MP4 文件缓存
    比 Python 逐帧渲染快 5-10x

    Args:
        img_dir: 图片目录
        target_size: 目标尺寸 (width, height)，默认 CAROUSEL_SIZE
        target_fps: 目标帧率，默认 CAROUSEL_FPS
    """
    import tempfile
    import hashlib
    import subprocess
    from moviepy import config as _mp_config

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if Path(f).suffix.lower() in exts
    ])
    W, H = target_size or CAROUSEL_SIZE
    fps = target_fps or CAROUSEL_FPS

    if not files:
        return ColorClip(size=(W, H), color=(30, 30, 50), duration=3)

    # —— MP4 文件缓存 ——
    cache_bits = [f"{Path(fp).name}:{os.stat(fp).st_mtime}:{os.stat(fp).st_size}" for fp in files]
    cache_bits.append(f"ffmpeg_secs{CAROUSEL_SECS}")
    cache_bits.append(f"size{W}x{H}")
    cache_bits.append(f"fps{fps}")
    if audio_path and os.path.isfile(audio_path):
        st = os.stat(audio_path)
        cache_bits.append(f"audio:{audio_path}:{st.st_mtime}:{st.st_size}")
    elif audio_path and os.path.isdir(audio_path):
        afiles = sorted([f for f in os.listdir(audio_path)
                        if Path(f).suffix.lower() in {'.mp3','.wav','.aac','.m4a','.flac','.ogg','.wma'}])
        for af in afiles:
            ap = os.path.join(audio_path, af)
            st = os.stat(ap)
            cache_bits.append(f"audio:{af}:{st.st_mtime}:{st.st_size}")
    cache_key = hashlib.md5("|".join(cache_bits).encode()).hexdigest()[:12]
    cache_path = os.path.join(model_dir(), f"carousel_{cache_key}.mp4")

    if os.path.exists(cache_path):
        try:
            cached = VideoFileClip(cache_path)
            print(f"  [轮播] 命中MP4缓存: {cache_key} ({cached.duration:.0f}s)")
            return cached
        except Exception:
            os.remove(cache_path)

    random.shuffle(files)

    # 计算每段时长
    seg_durs = []
    rem = CAROUSEL_SECS
    while rem > 1:
        d = random.uniform(6.0, 12.0)
        d = min(d, rem)
        if d < 1.0:
            break
        seg_durs.append(d)
        rem -= d
    n_segs = len(seg_durs)
    print(f"  [轮播] {n_segs} 段 FFmpeg zoompan ({CAROUSEL_SECS}s)")

    t_start = time.perf_counter()
    tmp_dir = tempfile.mkdtemp(prefix="carousel_")
    seg_files = []
    ffmpeg_bin = _mp_config.FFMPEG_BINARY

    try:
        for idx, dur_s in enumerate(seg_durs):
            src = files[idx % len(files)]
            seg_out = os.path.join(tmp_dir, f"seg_{idx:04d}.mp4")
            seg_files.append(seg_out)

            # 预处理图片到目标尺寸
            from PIL import Image as PILImage
            pil_img = PILImage.open(src).convert("RGB")
            scale_h = H / pil_img.height
            new_w = int(pil_img.width * scale_h)
            pil_img = pil_img.resize((new_w, H), PILImage.LANCZOS)
            left = max(0, (new_w - W) // 2)
            pil_img = pil_img.crop((left, 0, left + W, H))
            prepped = os.path.join(tmp_dir, f"prep_{idx:04d}.png")
            pil_img.save(prepped)

            # FFmpeg zoompan: 缓慢放大 (zoom 1.0 → 1.15 over duration)
            n_frames = max(1, int(dur_s * fps))
            # zoom = start_zoom + (end_zoom - start_zoom) * (n/n_frames)
            start_zoom = 1.0
            end_zoom = 1.0 + random.uniform(0.08, 0.18)
            zoom_expr = f"{start_zoom}+({end_zoom}-{start_zoom})*on/{n_frames}"
            # Random pan direction
            pan_x = "iw/2-(iw/zoom/2)"
            pan_y = "ih/2-(ih/zoom/2)"

            cmd = [
                ffmpeg_bin, "-y",
                "-loop", "1", "-i", prepped,
                "-vf", (f"zoompan=z='{zoom_expr}':"
                        f"d={n_frames}:s={W}x{H}:fps={fps}:"
                        f"x='{pan_x}':y='{pan_y}'"),
                "-t", f"{dur_s:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-crf", "23", "-pix_fmt", "yuv420p", "-an",
                seg_out
            ]
            subprocess.run(cmd, capture_output=True, timeout=120, check=True)

        dt_render = time.perf_counter() - t_start
        print(f"  [轮播] {n_segs}段 渲染: {dt_render:.1f}s")

        # 用 concat demuxer 拼接所有片段
        concat_list = os.path.join(tmp_dir, "concat.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for sf in seg_files:
                f.write(f"file '{sf.replace(chr(92), '/')}'\n")

        # 处理音频
        audio_cmd = []
        if audio_path:
            actual = audio_path
            if os.path.isdir(audio_path):
                aexts = {'.mp3', '.wav', '.aac', '.m4a', '.flac', '.ogg', '.wma'}
                afiles = sorted([f for f in os.listdir(audio_path)
                               if Path(f).suffix.lower() in aexts])
                actual = os.path.join(audio_path, afiles[0]) if afiles else None
            if actual and os.path.isfile(actual):
                total_dur = sum(seg_durs)
                audio_cmd = [
                    "-stream_loop", "-1", "-i", actual,
                    "-c:a", "aac", "-b:a", "128k",
                    "-shortest",
                ]
                print(f"  [轮播音频] {Path(actual).name}")

        concat_cmd = [
            ffmpeg_bin, "-y",
            "-f", "concat", "-safe", "0", "-i", concat_list,
        ] + audio_cmd + [
            "-c:v", "copy" if not audio_cmd else "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            cache_path
        ]
        subprocess.run(concat_cmd, capture_output=True, timeout=300, check=True)

        dt_total = time.perf_counter() - t_start
        size_mb = os.path.getsize(cache_path) / 1024 / 1024
        print(f"  [轮播] 总耗时: {dt_total:.0f}s, {size_mb:.0f}MB, "
              f"缓存: {cache_key}")

        result = VideoFileClip(cache_path)
        return result

    except Exception as e:
        print(f"  [轮播] FFmpeg 路径失败: {e}，回退 Python 逐帧渲染")
        import traceback
        traceback.print_exc()
        # 清理失败的临时文件
        for sf in seg_files:
            try: os.remove(sf)
            except: pass
        try:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except:
            pass
        return _make_carousel_python(img_dir, target_size, target_fps, audio_path, cache_path)

    finally:
        # 清理临时文件（保留缓存 MP4）
        for sf in seg_files:
            try: os.remove(sf)
            except: pass
        try:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except:
            pass


def _make_carousel_python(img_dir, target_size=None, target_fps=None,
                           audio_path=None, cache_path=None):
    """Python 逐帧渲染版本，作为 FFmpeg 的降级方案"""
    import tempfile
    import hashlib

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if Path(f).suffix.lower() in exts
    ])
    W, H = target_size or CAROUSEL_SIZE
    fps = target_fps or CAROUSEL_FPS

    if not files:
        return ColorClip(size=(W, H), color=(30, 30, 50), duration=3)

    random.shuffle(files)

    # 计算每段时长
    seg_durs = []
    rem = CAROUSEL_SECS
    while rem > 1:
        d = random.uniform(6.0, 12.0)
        d = min(d, rem)
        if d < 1.0:
            break
        seg_durs.append(d)
        rem -= d
    n_segs = len(seg_durs)
    print(f"  [轮播-Python] {n_segs} 段, 每段 6-12s")

    from PIL import Image as PILImage
    from moviepy import VideoClip as _VideoClip

    t_start = time.perf_counter()
    clips = []
    for idx, dur_s in enumerate(seg_durs):
        src = files[idx % len(files)]
        try:
            # 预处理图片：按高度缩放后居中裁剪到目标尺寸
            pil_img = PILImage.open(src).convert("RGB")
            scale_h = H / pil_img.height
            new_w = int(pil_img.width * scale_h)
            pil_img = pil_img.resize((new_w, H), PILImage.LANCZOS)
            left = max(0, (new_w - W) // 2)
            pil_img = pil_img.crop((left, 0, left + W, H))
            base = np.array(pil_img)

            # 特效: 放大/缩小/呼吸/平移/魔方/对角/旋转
            fx = random.choice(["in", "out", "combo", "pan", "cube", "diag", "rot"])
            # 缩放幅度更激进: 10%~20%
            zs = random.uniform(1.0, 1.03)
            ze = random.uniform(1.10, 1.20)
            if fx == "out":
                zs, ze = ze, zs
            elif fx == "combo":
                z_mid = random.uniform(1.10, 1.18)
            elif fx == "pan":
                pan_dir = random.choice(["left", "right", "up", "down"])
            elif fx == "diag":
                diag_dir = random.choice(["lu", "ru", "ld", "rd"])
            elif fx == "cube":
                cube_dir = random.choice([-1, 1])
            elif fx == "rot":
                rot_angle = random.uniform(2.0, 5.0) * random.choice([-1, 1])

            def _make_frame(t, _base=base, _dur=dur_s, _fx=fx,
                           _zs=zs, _ze=ze,
                           _zm=z_mid if fx == "combo" else 1.0,
                           _pd=pan_dir if fx == "pan" else "",
                           _dd=diag_dir if fx == "diag" else "",
                           _cd=cube_dir if fx == "cube" else 0,
                           _ra=rot_angle if fx == "rot" else 0):
                progress = min(t / _dur, 1.0) if _dur > 0 else 0
                h, w = _base.shape[:2]

                if _fx == "combo":
                    scale = 1.0 + (_zm - 1.0) * (1.0 - abs(progress * 2 - 1.0))
                elif _fx == "cube":
                    angle = _cd * 0.12 * (1.0 - abs(progress * 2 - 1.0))
                    sx = int(w * abs(angle))
                    sy = int(h * abs(angle) * 0.3)
                    src_pts = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
                    if _cd > 0:
                        dst_pts = np.float32([[sx, sy], [w, -sy], [0, h - sy], [w - sx, h + sy]])
                    else:
                        dst_pts = np.float32([[-sx, -sy], [w - sx, sy], [sx, h + sy], [w, h - sy]])
                    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                    warped = cv2.warpPerspective(_base, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                    scale = 1.0 + 0.05 * (1.0 - abs(progress * 2 - 1.0))
                    zh, zw = int(h * scale), int(w * scale)
                    zoomed = cv2.resize(warped, (zw, zh))
                    y1, x1 = (zh - h) // 2, (zw - w) // 2
                    return zoomed[y1:y1 + h, x1:x1 + w]
                elif _fx == "rot":
                    # 轻微旋转 + 缩放
                    angle = _ra * progress
                    scale = _zs + (_ze - _zs) * progress
                    zh, zw = int(h * scale), int(w * scale)
                    zoomed = cv2.resize(_base, (zw, zh))
                    center = (zw // 2, zh // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(zoomed, M, (zw, zh), borderMode=cv2.BORDER_REFLECT)
                    y1, x1 = (zh - h) // 2, (zw - w) // 2
                    return rotated[y1:y1 + h, x1:x1 + w]
                else:
                    scale = _zs + (_ze - _zs) * progress

                zh = int(h * scale)
                zw = int(w * scale)
                zoomed = cv2.resize(_base, (zw, zh))

                max_sx = max(0, (zw - w)) // 2
                max_sy = max(0, (zh - h)) // 2

                if _fx == "pan":
                    if _pd == "left":    sx, sy = int(max_sx * (1 - progress)), max_sy
                    elif _pd == "right": sx, sy = int(max_sx * progress), max_sy
                    elif _pd == "up":    sx, sy = max_sx, int(max_sy * (1 - progress))
                    else:                sx, sy = max_sx, int(max_sy * progress)
                elif _fx == "diag":
                    # 对角线平移
                    if _dd == "lu":   sx, sy = int(max_sx * (1 - progress)), int(max_sy * (1 - progress))
                    elif _dd == "ru": sx, sy = int(max_sx * progress), int(max_sy * (1 - progress))
                    elif _dd == "ld": sx, sy = int(max_sx * (1 - progress)), int(max_sy * progress)
                    else:             sx, sy = int(max_sx * progress), int(max_sy * progress)
                else:
                    sx, sy = (zw - w) // 2, (zh - h) // 2

                return zoomed[sy:sy + h, sx:sx + w]

            vclip = _VideoClip(_make_frame, duration=dur_s).with_fps(fps)
            clips.append(vclip)
        except Exception as e:
            print(f"  [轮播] 图片 {src} 加载失败: {e}")
            continue

    if not clips:
        return ColorClip(size=CAROUSEL_SIZE, color=(30, 30, 50), duration=3)

    carousel = concatenate_videoclips(clips, method="chain")
    carousel = carousel.with_fps(fps)
    carousel = carousel.with_duration(sum(seg_durs))

    dt = time.perf_counter() - t_start
    print(f"  [轮播] {CAROUSEL_SECS}s 准备: {dt:.1f}s ({len(clips)} 张图片)")

    # 轮播音频（自动循环到轮播时长）
    if audio_path:
        actual = audio_path
        if os.path.isdir(audio_path):
            # 文件夹：自动取第一个音频文件
            audio_exts = {'.mp3', '.wav', '.aac', '.m4a', '.flac', '.ogg', '.wma'}
            files = sorted([f for f in os.listdir(audio_path)
                          if Path(f).suffix.lower() in audio_exts])
            if files:
                actual = os.path.join(audio_path, files[0])
            else:
                print(f"  [轮播音频] 文件夹中无音频: {audio_path}")
                actual = None
        if actual and os.path.isfile(actual):
            try:
                from moviepy import AudioFileClip, concatenate_audioclips
                audio = AudioFileClip(actual)
                target_dur = sum(seg_durs)
                if audio.duration >= target_dur:
                    audio = audio.subclipped(0, target_dur)
                else:
                    loops = int(target_dur / audio.duration) + 1
                    audio = concatenate_audioclips([audio] * loops).subclipped(0, target_dur)
                carousel = carousel.with_audio(audio)
                print(f"  [轮播音频] {Path(actual).name} ({audio.duration:.0f}s)")
            except Exception as e:
                print(f"  [轮播音频] 加载失败: {e}")
        elif not os.path.isdir(audio_path):
            print(f"  [轮播音频] 文件不存在: {audio_path}")

    # —— 写入 MP4 缓存（首次生成后缓存，后续直接 VideoFileClip 读取） ——
    try:
        hw_codec, _ = _encoder_args(use_hw=True)
        if hw_codec:
            _hw_write_videofile(carousel, cache_path, fps=fps, codec=hw_codec, bitrate="10M")
        else:
            carousel.write_videofile(cache_path, fps=fps, logger=None, preset="medium", threads=4)
        print(f"  [轮播] MP4缓存已写入: {Path(cache_path).stem}")
        # 返回缓存的 VideoFileClip（后续编码直接ffmpeg解码，无需Python逐帧回调）
        cached = VideoFileClip(cache_path)
        return cached
    except Exception as e:
        print(f"  [轮播] 缓存写入失败: {e}")
        if os.path.exists(cache_path):
            os.remove(cache_path)
        return carousel


# ---- 6.5 剪映草稿导出 ----
def _get_capcut_draft_root():
    """获取剪映的实际草稿根目录"""
    import json as _json

    # 剪映的草稿索引目录
    index_dir = os.path.join(
        os.environ.get("LOCALAPPDATA", ""),
        r"JianyingPro\User Data\Projects\com.lveditor.draft"
    )

    # 尝试从 root_meta_info.json 读取实际的草稿根目录
    root_meta = os.path.join(index_dir, "root_meta_info.json")
    if os.path.exists(root_meta):
        try:
            with open(root_meta, "r", encoding="utf-8") as f:
                meta = _json.load(f)
            stores = meta.get("all_draft_store", [])
            if stores:
                # 取最近修改的草稿的 root_path
                latest = max(stores, key=lambda s: s.get("tm_draft_modified", 0))
                draft_root = latest.get("draft_root_path", "")
                if draft_root and os.path.isdir(draft_root):
                    return draft_root, root_meta
        except Exception:
            pass

    # 回退：使用索引目录本身
    os.makedirs(index_dir, exist_ok=True)
    return index_dir, None


def _register_capcut_draft(draft_name, draft_path, root_meta_path):
    """在 root_meta_info.json 中注册新草稿"""
    import json as _json
    import uuid as _uuid
    import time as _time

    # 如果 root_meta_path 为 None，使用默认的索引目录
    if not root_meta_path:
        index_dir = os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            r"JianyingPro\User Data\Projects\com.lveditor.draft"
        )
        os.makedirs(index_dir, exist_ok=True)
        root_meta_path = os.path.join(index_dir, "root_meta_info.json")

    # 读取或创建 root_meta
    if os.path.exists(root_meta_path):
        try:
            with open(root_meta_path, "r", encoding="utf-8") as f:
                meta = _json.load(f)
        except Exception:
            meta = {"all_draft_store": []}
    else:
        meta = {"all_draft_store": []}

    try:

        now_us = int(_time.time() * 1_000_000)
        draft_root = str(Path(os.path.dirname(draft_path)))

        entry = {
            "cloud_draft_cover": False,
            "cloud_draft_sync": False,
            "draft_cloud_last_action_download": False,
            "draft_cloud_purchase_info": "",
            "draft_cloud_template_id": "",
            "draft_cloud_tutorial_info": "",
            "draft_cloud_videocut_purchase_info": "",
            "draft_cover": "",
            "draft_fold_path": draft_path.replace("\\", "/"),
            "draft_id": str(_uuid.uuid4()).upper(),
            "draft_is_ai_shorts": False,
            "draft_is_cloud_temp_draft": False,
            "draft_is_invisible": False,
            "draft_is_web_article_video": False,
            "draft_json_file": os.path.join(draft_path, "draft_content.json").replace("\\", "/"),
            "draft_name": draft_name,
            "draft_new_version": "",
            "draft_root_path": draft_root.replace("\\", "/"),
            "draft_timeline_materials_size": 0,
            "draft_type": "",
            "draft_web_article_video_enter_from": "",
            "streaming_edit_draft_ready": True,
            "tm_draft_cloud_completed": "",
            "tm_draft_cloud_entry_id": -1,
            "tm_draft_cloud_modified": 0,
            "tm_draft_cloud_parent_entry_id": -1,
            "tm_draft_cloud_space_id": -1,
            "tm_draft_cloud_user_id": -1,
            "tm_draft_create": now_us,
            "tm_draft_modified": now_us,
            "tm_draft_removed": 0,
            "tm_duration": 0,
        }

        stores = meta.get("all_draft_store", [])
        stores.insert(0, entry)
        meta["all_draft_store"] = stores

        with open(root_meta_path, "w", encoding="utf-8") as f:
            _json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  [剪映] 注册草稿到索引失败: {e}")


def export_to_capcut(video_path, draft_name=None):
    """将处理后的视频导出为剪映草稿（含视频+音频轨道）"""
    try:
        from pyJianYingDraft import DraftFolder, trange, VideoMaterial, AudioMaterial
        from pyJianYingDraft import VideoSegment, AudioSegment, TrackType
    except ImportError:
        print("  [剪映] pyJianYingDraft 未安装，跳过导出")
        print("  安装: pip install pyJianYingDraft")
        return None

    if draft_name is None:
        draft_name = f"去重_{Path(video_path).stem}"

    # 获取视频信息
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if width <= 0 or height <= 0:
        print("  [剪映] 无法读取视频尺寸，跳过导出")
        return None

    try:
        from moviepy import config
        import subprocess as sp

        draft_root, root_meta_path = _get_capcut_draft_root()
        os.makedirs(draft_root, exist_ok=True)

        folder = DraftFolder(draft_root)
        script = folder.create_draft(draft_name, width, height, int(fps), allow_replace=True)
        draft_path = os.path.join(draft_root, draft_name)

        # 从视频提取音频到草稿文件夹
        audio_path = os.path.join(draft_path, "audio.wav")
        sp.run(
            [config.FFMPEG_BINARY, "-y", "-i", video_path,
             "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
             audio_path],
            capture_output=True, timeout=30,
        )

        # 添加视频
        video_mat = VideoMaterial(video_path)
        script.add_material(video_mat)
        script.add_track(TrackType.video, "视频")
        script.add_segment(VideoSegment(video_mat, target_timerange=trange(0, video_mat.duration)), "视频")

        # 添加音频（如果有）
        if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            audio_mat = AudioMaterial(audio_path)
            script.add_material(audio_mat)
            script.add_track(TrackType.audio, "音频")
            script.add_segment(AudioSegment(audio_mat, target_timerange=trange(0, audio_mat.duration)), "音频")

        script.save()

        # 注册到剪映的草稿索引
        _register_capcut_draft(draft_name, draft_path, root_meta_path)

        print(f"  [剪映] 已导出草稿: {draft_name}")
        return draft_name
    except Exception as e:
        print(f"  [剪映] 导出失败: {e}")
        import traceback
        traceback.print_exc()
        return None


# ---- 报告 ----
def print_report(stats, bad):
    print()
    print("  " + "=" * 50)
    print(f"  分析报告")
    print("  " + "=" * 50)
    print(f"  总时长:     {stats['total']:>8.1f}s")
    print(f"  保留:       {stats['good']:>8.1f}s  ({stats['good']/stats['total']*100:.0f}%)")
    print(f"  处理:       {stats['bad']:>8.1f}s  ({stats['bad']/stats['total']*100:.0f}%)")
    if stats["face_sec"] > 0:
        print(f"    人脸:     {stats['face_sec']:>8.1f}s")
    if stats["brand_sec"] > 0:
        print(f"    品牌:     {stats['brand_sec']:>8.1f}s")
    print(f"  分析速度:   {stats['rate']:>8.0f} 帧/s")
    print(f"  分析耗时:   {stats['time']:>8.1f}s")
    print("  " + "=" * 50)
    if bad:
        print(f"\n  问题片段 (前10):")
        for s, e, r in bad[:10]:
            print(f"    {s:>6.1f}s - {e:>6.1f}s  [{e-s:>5.1f}s] {r}")
        if len(bad) > 10:
            print(f"    ... 共 {len(bad)} 段")
    print()


def _auto_detect_media(directory):
    """自动检测目录中的图片和音频，返回 (carousel_dir, carousel_audio)"""
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    audio_exts = {'.mp3', '.wav', '.aac', '.m4a', '.flac', '.ogg', '.wma'}

    has_img = any(Path(f).suffix.lower() in img_exts for f in os.listdir(directory))
    audio_files = sorted([f for f in os.listdir(directory)
                         if Path(f).suffix.lower() in audio_exts])

    car_dir = directory if has_img else None
    car_audio = os.path.join(directory, audio_files[0]) if audio_files else None

    if has_img:
        print(f"  [自动检测] 图片: {directory} ({sum(1 for f in os.listdir(directory) if Path(f).suffix.lower() in img_exts)}张)")
    if car_audio:
        print(f"  [自动检测] 音频: {audio_files[0]}")
    return car_dir, car_audio


# ---- main ----
def _run_mashup_mode(args):
    """混剪模式入口"""
    global CAROUSEL_SECS
    CAROUSEL_SECS = args.carousel_secs

    input_dir = args.mashup
    output_dir = args.output or str(Path(input_dir) / "mashup_output")

    carousel_dir = args.carousel_dir
    carousel_audio = args.carousel_audio

    # 如果用户没指定图片/音频路径，自动从素材目录检测
    if not carousel_dir or not carousel_audio:
        auto_dir, auto_audio = _auto_detect_media(input_dir)
        if not carousel_dir:
            carousel_dir = auto_dir
        if not carousel_audio:
            carousel_audio = auto_audio

    face = None if args.keep_faces else FaceProcessor()
    brand = None if args.keep_brands else BrandProcessor()

    mg = MashupGenerator(input_dir, face_proc=face, brand_proc=brand)
    mg._use_hw = not args.no_hw
    outputs = mg.run(
        output_dir,
        count=args.mashup_count,
        blur_faces=(face is not None and not args.cut_faces),
        min_dur=args.mashup_min_dur,
        max_dur=args.mashup_max_dur,
        sample=args.sample,
        use_scene=not args.no_scene,
        capcut=args.capcut,
        carousel_dir=carousel_dir,
        carousel_audio=carousel_audio,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(f"\n  输出目录: {output_dir}")
        for o in outputs:
            size_mb = os.path.getsize(o) / 1024 / 1024
            print(f"    {o} ({size_mb:.1f}MB)")


def main():
    p = argparse.ArgumentParser(description="视频号去重流水线")
    p.add_argument("video", nargs="?", help="输入视频（单视频模式）")
    p.add_argument("--keep-faces", action="store_true", help="不处理人脸")
    p.add_argument("--cut-faces", action="store_true", help="直接裁剪含人脸片段（与模糊互斥）")
    p.add_argument("--keep-brands", action="store_true", help="不检测品牌")
    p.add_argument("--cut-brands", action="store_true", help="裁剪品牌片段")
    p.add_argument("--carousel-dir", help="片尾图片目录")
    p.add_argument("--carousel-audio", help="轮播背景音频路径 (mp3/wav/aac, 自动循环)")
    p.add_argument("--carousel-secs", type=int, default=480, help="轮播时长(秒)")
    p.add_argument("--sample", type=int, default=10, help="采样间隔(帧)")
    p.add_argument("--no-scene", action="store_true", help="禁用场景跳帧")
    p.add_argument("--no-hw", action="store_true", help="禁用硬件编码，使用 x264")
    p.add_argument("--dry-run", action="store_true", help="仅分析")
    p.add_argument("--capcut", action="store_true", help="导出处理后的视频到剪映草稿")
    p.add_argument("--capcut-name", help="剪映草稿名称 (默认: 去重_文件名)")
    p.add_argument("-o", "--output", help="输出路径")
    p.add_argument("--export-segments", action="store_true",
                   help="导出每个干净片段为独立文件（而非拼接）")
    p.add_argument("--output-dir", help="片段输出目录（默认: 视频同目录）")
    # 混剪模式参数
    p.add_argument("--mashup", help="混剪模式: 指定视频目录，分析所有视频并生成混剪输出")
    p.add_argument("--mashup-count", type=int, default=8, help="混剪输出数量 (默认: 8)")
    p.add_argument("--mashup-min-dur", type=int, default=15, help="每个混剪视频的最小时长(秒) (默认: 15)")
    p.add_argument("--mashup-max-dur", type=int, default=180, help="每个混剪视频的最大时长(秒) (默认: 180)")
    args = p.parse_args()

    # 混剪模式分支
    if args.mashup:
        if not os.path.isdir(args.mashup):
            print(f"[错误] 目录不存在: {args.mashup}")
            sys.exit(1)
        _run_mashup_mode(args)
        return

    if not args.video:
        p.error("请指定输入视频，或使用 --mashup <目录> 进入混剪模式")

    if not os.path.exists(args.video):
        print(f"[错误] 文件不存在: {args.video}")
        sys.exit(1)

    global CAROUSEL_SECS
    CAROUSEL_SECS = args.carousel_secs

    inp = Path(args.video)
    out = args.output or str(inp.parent / f"{inp.stem}_processed{inp.suffix}")

    print()
    print("  " + "=" * 50)
    print("  视频号去重流水线")
    print("  " + "=" * 50)
    print(f"  输入:  {args.video}")
    print(f"  输出:  {out}")
    face_mode = '保留' if args.keep_faces else '裁剪' if args.cut_faces else '模糊'
    brand_mode = '裁剪' if args.cut_brands else '跳过' if args.keep_brands else '标记'
    print(f"  人脸:  {face_mode}")
    print(f"  品牌:  {brand_mode}")
    print(f"  轮播:  {args.carousel_secs}s" if args.carousel_dir else "  轮播:  无")
    print("  " + "=" * 50)

    face = None if args.keep_faces else FaceProcessor()
    brand = None if args.keep_brands else BrandProcessor()

    a = Analyzer(args.video, face, brand)
    good, bad, stats = a.run(args.sample, use_scene=not args.no_scene)

    print_report(stats, bad)

    if args.dry_run:
        return

    cut_faces = args.cut_faces and face is not None
    cut_brands = args.cut_brands and brand and brand.net
    keep = good if (cut_faces or cut_brands) else [(0, stats["total"])]
    # 裁剪模式下不需要逐帧模糊
    render_face = None if cut_faces else face

    if args.export_segments:
        seg_dir = args.output_dir or str(inp.parent)
        t0 = time.perf_counter()
        out_files = export_segments(
            args.video, keep, seg_dir,
            face_proc=render_face,
            use_hw=not args.no_hw,
            min_dur=0.5
        )
        dt = time.perf_counter() - t0
        print(f"\n  [总耗时] {dt:.0f}s ({dt/60:.1f}分钟)")
        print(f"  [输出] {len(out_files)} 个片段 -> {seg_dir}")
        for f in out_files:
            size_mb = os.path.getsize(f) / 1024 / 1024
            print(f"    {Path(f).name} ({size_mb:.1f}MB)")
    else:
        t0 = time.perf_counter()
        render_video(args.video, keep, out, render_face, carousel_dir=args.carousel_dir, carousel_audio=args.carousel_audio)
        dt = time.perf_counter() - t0
        print(f"\n  [总耗时] {dt:.0f}s ({dt/60:.1f}分钟)")
        print(f"  [输出] {out}")

        if args.capcut:
            export_to_capcut(out, args.capcut_name)


if __name__ == "__main__":
    main()
