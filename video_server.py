#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
视频去重处理 Web 服务
启动: python video_server.py
访问: http://localhost:8888
"""

import os
import sys
import json
import time
import base64
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template_string

# 导入处理模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_dedup import (FaceProcessor, BrandProcessor, Analyzer,
                           render_video, export_segments, make_carousel,
                           export_to_capcut, MashupGenerator,
                           MASHUP_TARGET_SIZE, MASHUP_TARGET_FPS,
                           _auto_detect_media)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB

UPLOAD_DIR = Path(tempfile.gettempdir()) / "video_dedup_uploads"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "video_dedup_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 存储每个会话的处理状态
sessions = {}


def get_session(sid):
    if sid not in sessions:
        sessions[sid] = {
            "video_path": None,
            "face_proc": None,
            "brand_proc": None,
            "status": "idle",
            "progress": 0,
            "message": "",
            "stats": None,
            "output_path": None,
            "export_mode": "merge",     # "merge" or "segments"
            "segment_files": [],        # [{path, name, size_bytes, duration, index}]
            "clean_videos": [],         # [{path, name, w, h, fps, dur}]
            # 混剪模式
            "mashup_dir": None,
            "mashup_videos": [],
            "mashup_segments": [],
            "mashup_stats": {},
            "mashup_outputs": [],
        }
    return sessions[sid]


# ---- 页面 ----
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


# ---- API ----
@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("video")
    if not f:
        return jsonify({"error": "未选择文件"}), 400

    sid = request.form.get("sid", "default")
    mode = request.form.get("mode", "single")
    ext = Path(f.filename).suffix or ".mp4"
    path = UPLOAD_DIR / f"{sid}_{int(time.time())}{ext}"
    f.save(str(path))

    s = get_session(sid)

    # 获取视频信息
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = round(frames / fps, 1) if fps > 0 else 0
    cap.release()

    if mode == "clean":
        s["clean_videos"].append({
            "path": str(path),
            "name": f.filename,
            "w": w, "h": h, "fps": round(fps, 1), "dur": dur,
        })
        s["status"] = "uploaded"
    else:
        s["video_path"] = str(path)
        s["status"] = "uploaded"

    return jsonify({
        "filename": f.filename,
        "name": f.filename,
        "duration": dur,
        "fps": round(fps, 1),
        "frames": frames,
        "width": w,
        "height": h,
        "ok": True,
    })


@app.route("/api/clean/videos")
def api_clean_videos():
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    return jsonify({"ok": True, "videos": s.get("clean_videos", [])})


@app.route("/api/clean/scan", methods=["POST"])
def api_clean_scan():
    """扫描本地目录，直接填充 clean_videos（无需上传）"""
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    directory = data.get("directory", "").strip()

    if not directory or not os.path.isdir(directory):
        return jsonify({"error": "目录不存在"}), 400

    s = get_session(sid)
    EXTS = {'.mp4', '.avi', '.mov', '.webm', '.mkv'}
    videos = []
    for p in sorted(Path(directory).iterdir()):
        if p.suffix.lower() in EXTS and p.is_file():
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            dur = round(frames / fps, 1) if fps > 0 else 0
            # 跳过无效视频（0帧或0尺寸）
            if frames <= 0 or w <= 0 or h <= 0 or dur <= 0:
                print(f"  [跳过无效] {p.name}: frames={frames} size={w}x{h} dur={dur}")
                continue
            videos.append({
                "path": str(p),
                "name": p.name,
                "w": w, "h": h, "fps": round(fps, 1), "dur": dur,
            })

    if len(videos) < 1:
        return jsonify({"error": "目录中没有可用的视频文件"}), 400

    s["clean_videos"] = videos
    s["status"] = "uploaded"

    return jsonify({
        "ok": True,
        "videos": videos,
        "count": len(videos),
    })


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    sample_rate = data.get("sample_rate", 5)
    use_scene = data.get("use_scene", True)
    face_mode = data.get("face_mode", "blur")  # blur / cut / none
    cut_brands = data.get("cut_brands", False)

    s = get_session(sid)
    if not s["video_path"]:
        return jsonify({"error": "请先上传视频"}), 400

    s["face_mode"] = face_mode
    s["face_proc"] = FaceProcessor() if face_mode != "none" else None
    s["brand_proc"] = BrandProcessor() if cut_brands else None
    s["status"] = "analyzing"

    analyzer = Analyzer(s["video_path"], s["face_proc"], s["brand_proc"])
    good, bad, stats = analyzer.run(sample_rate, use_scene=use_scene)

    s["stats"] = stats
    s["good_segments"] = good
    s["bad_segments"] = bad
    s["status"] = "analyzed"

    return jsonify({"stats": stats, "bad_segments": [list(b) for b in bad], "ok": True})


@app.route("/api/preview-frames", methods=["POST"])
def api_preview_frames():
    """返回视频中带检测框的采样帧（base64）"""
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    count = data.get("count", 10)
    sample_rate = data.get("sample_rate")
    use_scene = data.get("use_scene")

    s = get_session(sid)
    # 支持单视频面板和纯净片段面板
    video_path = s.get("video_path")
    if not video_path:
        clean_videos = s.get("clean_videos", [])
        if clean_videos:
            video_path = clean_videos[0]["path"]
    if not video_path:
        return jsonify({"error": "请先上传或扫描视频"}), 400

    # 确保处理器已初始化
    face_mode = data.get("face_mode", "blur")
    if s.get("face_proc") is None and face_mode != "none":
        s["face_proc"] = FaceProcessor()
    if s.get("brand_proc") is None:
        cut_brands = data.get("cut_brands", False)
        if cut_brands:
            s["brand_proc"] = BrandProcessor()

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 初始化处理器（如果还没初始化）
    if s["face_proc"] is None and s["brand_proc"] is None:
        s["face_proc"] = FaceProcessor()
        s["brand_proc"] = BrandProcessor()

    frames_data = []
    interval = max(1, total // count)

    for i in range(0, total, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = i / fps
        h, w = frame.shape[:2]
        display = frame.copy()

        face_count = 0
        brand_items = []

        if s["face_proc"]:
            faces = s["face_proc"].detect(frame)
            face_count = len(faces)
            for x, y, fw, fh in faces:
                cv2.rectangle(display, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
                cv2.putText(display, "Face", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if s["brand_proc"]:
            brands = s["brand_proc"].detect(frame)
            for x1, y1, x2, y2, name, conf in brands:
                brand_items.append({"name": name, "conf": round(conf, 2)})
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(display, f"{name}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # 缩放到合适大小
        max_w = 640
        if w > max_w:
            scale = max_w / w
            display = cv2.resize(display, (max_w, int(h * scale)))

        _, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf).decode()

        frames_data.append({
            "timestamp": round(timestamp, 1),
            "faces": face_count,
            "brands": brand_items,
            "has_face": face_count > 0,
            "has_brand": len(brand_items) > 0,
            "image": f"data:image/jpeg;base64,{b64}",
        })

        if len(frames_data) >= count:
            break

    cap.release()
    return jsonify({"frames": frames_data, "ok": True})


@app.route("/api/process", methods=["POST"])
def api_process():
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    carousel_dir = data.get("carousel_dir")
    carousel_audio = data.get("carousel_audio")
    carousel_duration = data.get("carousel_duration", 480)
    capcut = data.get("capcut", False)
    use_hw = data.get("use_hw", True)
    capcut_name = data.get("capcut_name")
    export_mode = data.get("export_mode", "merge")
    batch = data.get("batch", False)

    s = get_session(sid)
    has_clean_videos = bool(s.get("clean_videos"))
    if not s["video_path"] and not (export_mode == "segments" and batch and has_clean_videos):
        return jsonify({"error": "请先上传视频"}), 400

    face_mode = s.get("face_mode", "blur")
    s["export_mode"] = export_mode

    # 单视频的分析逻辑（批量 clean 模式跳过，在 do_batch_segments 内自行处理）
    if not (export_mode == "segments" and batch and has_clean_videos):
        if not s.get("stats"):
            if s["face_proc"] is None and face_mode != "none":
                s["face_proc"] = FaceProcessor()
            analyzer = Analyzer(s["video_path"], s["face_proc"], s["brand_proc"])
            good, bad, stats = analyzer.run()
            s["stats"] = stats
            s["good_segments"] = good
            s["bad_segments"] = bad

        stats = s["stats"]
        good = s.get("good_segments", [])

        cut_faces = face_mode == "cut" and s["face_proc"] is not None
        cut_brands = s["brand_proc"] is not None
        keep = good if (cut_faces or cut_brands) else [(0, stats["total"])]
        render_face = None if cut_faces else s["face_proc"]

    if export_mode == "segments":
        batch = data.get("batch", False)
        sample_rate = data.get("sample_rate", 30)
        use_scene = data.get("use_scene", True)
        cut_brands = data.get("cut_brands", False)
        min_dur = data.get("min_dur", 0.5)

        if batch and s.get("clean_videos"):
            # 批量模式：遍历 clean_videos 列表，逐条分析+导出
            s["status"] = "processing"
            s["progress"] = 0
            s["segment_files"] = []
            s["output_path"] = None
            seg_dir = str(OUTPUT_DIR / f"segments_{sid}_{int(time.time())}")
            videos = list(s["clean_videos"])

            def do_batch_segments():
                try:
                    face_mode = data.get("face_mode", "cut")
                    fp = FaceProcessor() if face_mode != "none" else None
                    bp = BrandProcessor() if cut_brands else None
                    all_files = []
                    capcut_sources = []
                    n = len(videos)
                    for idx, v in enumerate(videos):
                        s["progress"] = int((idx / n) * 90) if n > 0 else 0
                        s["message"] = f"处理 {idx+1}/{n}: {v['name']}"
                        try:
                            a = Analyzer(v["path"], fp, bp)
                            good, bad, stats = a.run(sample_rate, use_scene, verbose=False)

                            # 根据面部模式决定 keep 和渲染参数
                            if face_mode == "cut":
                                keep = good
                                render_face = None
                            elif face_mode == "blur":
                                all_segs = list(good) + [(bs, be) for bs, be, _ in bad]
                                all_segs.sort()
                                keep = all_segs if all_segs else [(0, stats["total"])]
                                render_face = fp
                            else:  # "none"
                                all_segs = list(good) + [(bs, be) for bs, be, _ in bad]
                                all_segs.sort()
                                keep = all_segs if all_segs else [(0, stats["total"])]
                                render_face = None

                            if not keep:
                                print(f"  [跳过] {v['name']}: 无可用片段")
                                continue
                            if capcut:
                                capcut_sources.append((v["path"], keep, render_face))
                            s["message"] = f"导出片段 {idx+1}/{n}: {v['name']}"
                            out_files = export_segments(
                                v["path"], keep, seg_dir,
                                face_proc=render_face,
                                use_hw=use_hw,
                                min_dur=min_dur
                            )
                            for fp_item in out_files:
                                all_files.append(fp_item)
                        except Exception as vid_err:
                            print(f"  [失败] {v['name']}: {vid_err}")
                            import traceback
                            traceback.print_exc()
                            continue

                    s["segment_files"] = []
                    for i, fp_item in enumerate(all_files):
                        size = os.path.getsize(fp_item)
                        s["segment_files"].append({
                            "path": fp_item,
                            "name": os.path.basename(fp_item),
                            "size_bytes": size,
                            "duration": 0,
                            "index": i,
                        })

                    # 剪映草稿导出：从原始源视频提取片段拼接（避免二次编码画质损失）
                    capcut_name = ""
                    if capcut and capcut_sources:
                        s["message"] = "正在导出剪映草稿..."
                        ts = time.strftime("%m%d_%H%M")
                        combined_path = os.path.join(seg_dir, f"纯净片段_{ts}.mp4")
                        try:
                            import video_dedup
                            from moviepy import VideoFileClip, concatenate_videoclips
                            import cv2 as _cv2
                            # 统一目标尺寸和帧率（竖屏 9:16 最常用）
                            TARGET_W, TARGET_H = 720, 1280
                            TARGET_FPS = 30
                            source_clips = []
                            for src_path, segs, render_face in capcut_sources:
                                src = VideoFileClip(src_path)
                                dur = src.duration
                                eps = 0.02
                                for seg_s, seg_e in segs:
                                    seg_s = max(0, seg_s)
                                    seg_e = min(seg_e, dur - eps)
                                    if seg_e - seg_s < 0.3:
                                        continue
                                    c = src.subclipped(seg_s, seg_e)
                                    # 归一化：统一分辨率 + FPS
                                    def _norm(frame, tw=TARGET_W, th=TARGET_H):
                                        return _cv2.resize(frame, (tw, th), interpolation=_cv2.INTER_LINEAR)
                                    c = c.image_transform(_norm)
                                    c = c.with_fps(TARGET_FPS)
                                    # 人脸模糊（如果开启了模糊模式）
                                    if render_face:
                                        def _blur(frame, rf=render_face):
                                            bgr = _cv2.cvtColor(frame, _cv2.COLOR_RGB2BGR)
                                            blurred, _ = rf.blur(bgr)
                                            return _cv2.cvtColor(blurred, _cv2.COLOR_BGR2RGB)
                                        c = c.image_transform(_blur)
                                    source_clips.append(c)
                            if source_clips:
                                final = concatenate_videoclips(source_clips, method="chain")
                                hw_codec, enc_args = video_dedup._encoder_args(use_hw=use_hw)
                                # 设置进度钩子，CapCut 渲染阶段 77% → 95%
                                def _capcut_hook(p, _base=77):
                                    s["progress"] = min(int(_base + p * 18), 95)
                                    s["message"] = f"导出剪映草稿... ({int(p*100)}%)"
                                video_dedup._progress_hook = _capcut_hook
                                if hw_codec:
                                    video_dedup._hw_write_videofile(final, combined_path,
                                        fps=TARGET_FPS, codec=hw_codec, **enc_args)
                                else:
                                    final.write_videofile(combined_path, fps=TARGET_FPS, logger=None, **enc_args)
                                video_dedup._progress_hook = None
                                s["message"] = "正在导出剪映草稿..."
                                export_to_capcut(combined_path)
                                capcut_name = f"去重_纯净片段_{ts}"
                        except Exception as ce:
                            import traceback
                            print(f"  [剪映] 导出失败: {ce}")
                            traceback.print_exc()

                    s["status"] = "done"
                    s["progress"] = 100
                    s["message"] = f"完成: {len(all_files)} 个片段" + (f" + 剪映: {capcut_name}" if capcut_name else "")
                except Exception as e:
                    import traceback
                    s["status"] = "error"
                    s["message"] = str(e)
                    traceback.print_exc()

            thread = threading.Thread(target=do_batch_segments)
            thread.start()
            return jsonify({"ok": True, "message": "批量导出已开始"})

        # 单视频片段模式
        s["status"] = "processing"
        s["progress"] = 0
        s["segment_files"] = []
        s["output_path"] = None
        seg_dir = str(OUTPUT_DIR / f"segments_{sid}_{int(time.time())}")

        def do_segments():
            try:
                s["message"] = "正在导出独立片段..."
                out_files = export_segments(
                    s["video_path"], keep, seg_dir,
                    face_proc=render_face,
                    use_hw=use_hw,
                    min_dur=0.5
                )
                s["segment_files"] = []
                for i, fp in enumerate(out_files):
                    size = os.path.getsize(fp)
                    s["segment_files"].append({
                        "path": fp,
                        "name": os.path.basename(fp),
                        "size_bytes": size,
                        "duration": keep[i][1] - keep[i][0] if i < len(keep) else 0,
                        "index": i,
                    })
                s["status"] = "done"
                s["progress"] = 100
            except Exception as e:
                s["status"] = "error"
                s["message"] = str(e)

        thread = threading.Thread(target=do_segments)
        thread.start()
        return jsonify({"ok": True, "message": "片段导出已开始"})

    # 合并模式：拼接为一条视频
    output_path = str(OUTPUT_DIR / f"output_{sid}_{int(time.time())}.mp4")
    s["output_path"] = output_path
    s["status"] = "processing"
    s["progress"] = 0

    def do_process():
        try:
            import video_dedup
            video_dedup.CAROUSEL_SECS = carousel_duration

            s["message"] = "正在渲染视频..."
            render_video(s["video_path"], keep, output_path,
                   face_proc=render_face,
                   carousel_dir=carousel_dir,
                   carousel_audio=carousel_audio,
                   use_hw=use_hw)

            if capcut:
                s["message"] = "正在导出剪映草稿..."
                export_to_capcut(output_path, capcut_name)

            s["status"] = "done"
            s["progress"] = 100
        except Exception as e:
            s["status"] = "error"
            s["message"] = str(e)

    thread = threading.Thread(target=do_process)
    thread.start()

    return jsonify({"ok": True, "message": "处理已开始"})


@app.route("/api/status")
def api_status():
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    return jsonify({
        "status": s["status"],
        "progress": s["progress"],
        "message": s["message"],
        "output_ready": s["output_path"] is not None and s["status"] == "done",
        "export_mode": s.get("export_mode", "merge"),
        "segment_files_count": len(s.get("segment_files", [])),
    })


@app.route("/api/download")
def api_download():
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    if not s["output_path"] or not os.path.exists(s["output_path"]):
        return jsonify({"error": "文件未就绪"}), 404
    return send_file(s["output_path"], as_attachment=True, download_name="processed.mp4")


@app.route("/api/segments/list")
def api_segments_list():
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    files = s.get("segment_files", [])
    if not files:
        return jsonify({"error": "无片段文件"}), 404
    result = []
    for f in files:
        if os.path.exists(f["path"]):
            result.append({
                "name": f["name"],
                "size_mb": round(f["size_bytes"] / 1024 / 1024, 1),
                "duration": round(f["duration"], 1),
                "index": f["index"],
            })
    return jsonify({"ok": True, "files": result, "count": len(result)})


@app.route("/api/segments/download/<int:index>")
def api_segment_download(index):
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    files = s.get("segment_files", [])
    if index < 0 or index >= len(files):
        return jsonify({"error": "索引无效"}), 404
    fp = files[index]["path"]
    if not os.path.exists(fp):
        return jsonify({"error": "文件不存在"}), 404
    return send_file(fp, as_attachment=True, download_name=files[index]["name"])


@app.route("/api/segments/zip")
def api_segments_zip():
    import zipfile
    from io import BytesIO

    sid = request.args.get("sid", "default")
    s = get_session(sid)
    files = s.get("segment_files", [])
    if not files:
        return jsonify({"error": "无片段文件"}), 404

    buf = BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if os.path.exists(f["path"]):
                zf.write(f["path"], f["name"])
    buf.seek(0)
    return send_file(buf, mimetype='application/zip',
                     as_attachment=True,
                     download_name=f"segments_{sid}.zip")


# ---- 混剪 API ----
@app.route("/api/mashup/scan", methods=["POST"])
def api_mashup_scan():
    """扫描目录中的视频文件"""
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    directory = data.get("directory", "").strip()

    if not directory or not os.path.isdir(directory):
        return jsonify({"error": "目录不存在"}), 400

    s = get_session(sid)
    try:
        mg = MashupGenerator(directory)
        mg.scan()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    s["mashup_dir"] = directory
    s["mashup_videos"] = mg.videos
    s["status"] = "mashup_scanned"

    # 自动检测图片和音频
    auto_dir, auto_audio = _auto_detect_media(directory)

    return jsonify({
        "videos": [{
            "stem": v["stem"], "path": v["path"],
            "w": v["w"], "h": v["h"],
            "fps": round(v["fps"], 1), "dur": round(v["dur"], 1),
        } for v in mg.videos],
        "count": len(mg.videos),
        "auto_carousel_dir": auto_dir,
        "auto_carousel_audio": auto_audio,
        "ok": True,
    })


@app.route("/api/mashup/analyze", methods=["POST"])
def api_mashup_analyze():
    """分析目录中所有视频的可用片段"""
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    sample_rate = data.get("sample_rate", 5)
    use_scene = data.get("use_scene", True)
    face_mode = data.get("face_mode", "blur")
    cut_brands = data.get("cut_brands", False)

    s = get_session(sid)
    if not s["mashup_videos"]:
        return jsonify({"error": "请先扫描目录"}), 400

    s["status"] = "mashup_analyzing"
    face_proc = FaceProcessor() if face_mode != "none" else None
    brand_proc = BrandProcessor() if cut_brands else None

    mg = MashupGenerator(s["mashup_dir"], face_proc=face_proc, brand_proc=brand_proc)
    mg.videos = s["mashup_videos"]

    try:
        total_good, total_all = mg.analyze_all(sample=sample_rate, use_scene=use_scene)
    except ValueError as e:
        s["status"] = "mashup_scanned"
        return jsonify({"error": str(e)}), 400

    s["mashup_segments"] = mg.segments
    s["mashup_stats"] = mg.stats
    s["status"] = "mashup_analyzed"

    # 构建每个视频的统计
    per_video = []
    for v in mg.videos:
        st = mg.stats.get(v["path"], {})
        good = st.get("good", [])
        per_video.append({
            "stem": v["stem"],
            "dur": round(v["dur"], 1),
            "n_segments": len(good),
            "good_dur": round(sum(e - s for s, e in good), 1),
        })

    return jsonify({
        "per_video": per_video,
        "total_segments": len(mg.segments),
        "total_good_dur": round(total_good, 1),
        "total_dur": round(total_all, 1),
        "ok": True,
    })


@app.route("/api/mashup/generate", methods=["POST"])
def api_mashup_generate():
    """后台生成混剪视频"""
    data = request.get_json() or {}
    sid = data.get("sid", "default")
    count = data.get("count", 8)
    min_dur = data.get("min_dur", 15)
    max_dur = data.get("max_dur", 180)
    capcut = data.get("capcut", False)
    face_mode = data.get("face_mode", "blur")
    sample_rate = data.get("sample_rate", 5)
    use_scene = data.get("use_scene", True)
    carousel_dir = data.get("carousel_dir")
    carousel_audio = data.get("carousel_audio")
    carousel_duration = data.get("carousel_duration", 120)
    use_hw = data.get("use_hw", True)

    s = get_session(sid)

    # 如果还没分析过，先分析
    if not s["mashup_segments"]:
        if not s["mashup_videos"]:
            return jsonify({"error": "请先扫描目录"}), 400
        s["status"] = "mashup_analyzing"
        face_proc = FaceProcessor() if face_mode != "none" else None
        mg = MashupGenerator(s["mashup_dir"], face_proc=face_proc)
        mg.videos = s["mashup_videos"]
        try:
            total_good, total_all = mg.analyze_all(sample=sample_rate, use_scene=use_scene)
        except ValueError as e:
            s["status"] = "mashup_scanned"
            return jsonify({"error": str(e)}), 400
        s["mashup_segments"] = mg.segments
        s["mashup_stats"] = mg.stats
        s["status"] = "mashup_analyzed"

    s = get_session(sid)
    if not s["mashup_segments"]:
        return jsonify({"error": "请先分析视频"}), 400

    s["status"] = "mashup_generating"
    s["progress"] = 0
    s["mashup_outputs"] = []

    output_dir = str(OUTPUT_DIR / f"mashup_{sid}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    face_proc = FaceProcessor() if face_mode != "none" else None

    def do_generate():
        try:
            import video_dedup
            video_dedup.CAROUSEL_SECS = carousel_duration

            mg = MashupGenerator(s["mashup_dir"], face_proc=face_proc)
            mg.videos = s["mashup_videos"]
            mg.segments = s["mashup_segments"]
            mg.stats = s["mashup_stats"]
            mg._use_hw = use_hw

            s["message"] = "正在生成混剪方案..."
            plans = mg.generate_plans(count, min_dur, max_dur)
            outputs = []
            n_plans = len(plans)

            for i, plan in enumerate(plans):
                fname = f"mashup_{i + 1:02d}.mp4"
                opath = str(Path(output_dir) / fname)

                # 设置模块级进度钩子（编码期间每~10%触发一次）
                def make_hook(_i=i, _n=n_plans, _fname=fname):
                    def hook(p):
                        inner_pct = int((_i + p) / _n * 90)
                        s["progress"] = min(inner_pct, 90)
                        s["message"] = f"渲染 {_i+1}/{_n}: {_fname} ({int(p*100)}%)"
                    return hook
                video_dedup._progress_hook = make_hook()

                result = mg.render_plan(plan, opath,
                                        blur_faces=(face_mode == 'blur'),
                                        carousel_dir=carousel_dir,
                                        carousel_audio=carousel_audio)
                video_dedup._progress_hook = None
                if result:
                    outputs.append(result)
                    if capcut:
                        export_to_capcut(result)

            s["mashup_outputs"] = outputs
            s["status"] = "done"
            s["progress"] = 100
            s["message"] = f"完成: {len(outputs)} 个混剪视频"
        except Exception as e:
            s["status"] = "error"
            s["message"] = str(e)

    thread = threading.Thread(target=do_generate)
    thread.start()

    return jsonify({"ok": True, "message": "混剪生成已开始"})


@app.route("/api/mashup/list")
def api_mashup_list():
    """列出已生成的混剪输出"""
    sid = request.args.get("sid", "default")
    s = get_session(sid)

    outputs = []
    for path in s["mashup_outputs"]:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / 1024 / 1024
            outputs.append({
                "name": Path(path).name,
                "size_mb": round(size_mb, 1),
                "index": len(outputs),
            })

    return jsonify({"outputs": outputs, "ok": True})


@app.route("/api/mashup/download/<int:index>")
def api_mashup_download(index):
    """下载指定索引的混剪输出"""
    sid = request.args.get("sid", "default")
    s = get_session(sid)

    if index < 0 or index >= len(s["mashup_outputs"]):
        return jsonify({"error": "索引无效"}), 404

    path = s["mashup_outputs"][index]
    if not os.path.exists(path):
        return jsonify({"error": "文件不存在"}), 404

    return send_file(path, as_attachment=True,
                     download_name=Path(path).name)


# ---- HTML ----
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>视频号去重处理工具</title>
<style>
  :root {
    --bg: #080810; --panel: #0f0f23; --accent: #e94560;
    --accent2: #16213e; --text: #e4e4e8; --text2: #8888a0;
    --border: #1e1e3a; --success: #2ecc71; --warning: #f39c12;
    --radius: 10px;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    font-size: 13px; line-height: 1.5;
  }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

  /* Header */
  header {
    background: linear-gradient(180deg, rgba(15,15,35,0.98) 0%, rgba(15,15,35,0.95) 100%);
    backdrop-filter: blur(12px); border-bottom: 1px solid var(--border);
    padding: 10px 24px; display: flex; align-items: center; gap: 10px;
    position: sticky; top:0; z-index: 10;
  }
  header h1 {
    font-size: 18px; font-weight: 700;
    background: linear-gradient(135deg, var(--accent), #ff6b6b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  header .badge {
    font-size: 10px; padding: 3px 8px; border-radius: 10px;
    background: rgba(233,69,96,0.15); color: var(--accent);
    border: 1px solid rgba(233,69,96,0.3);
  }

  /* Layout */
  .layout { display: flex; height: calc(100vh - 49px); }
  .sidebar {
    width: 360px; min-width: 360px; background: var(--panel);
    border-right: 1px solid var(--border); overflow-y: auto; padding: 14px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .main {
    flex: 1; overflow-y: auto; padding: 20px;
    background: radial-gradient(ellipse at 50% 0%, rgba(233,69,96,0.04) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 80%, rgba(46,204,113,0.02) 0%, transparent 50%);
  }

  /* Mode tabs */
  .mode-tabs {
    display: flex; gap: 0; margin-bottom: 2px; border-radius: var(--radius);
    overflow: hidden; border: 1px solid var(--border);
  }
  .mode-tab {
    flex: 1; padding: 10px 0; cursor: pointer; font-size: 12px; font-weight: 600;
    text-align: center; transition: all 0.25s; border: none;
    background: rgba(255,255,255,0.02); color: var(--text2);
    position: relative;
  }
  .mode-tab:hover { background: rgba(233,69,96,0.08); color: var(--text); }
  .mode-tab.active {
    background: linear-gradient(135deg, var(--accent), #c0392b); color: #fff;
    box-shadow: 0 2px 8px rgba(233,69,96,0.3);
  }

  /* Cards */
  .card {
    background: rgba(255,255,255,0.02); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px;
    transition: border-color 0.2s;
  }
  .card:hover { border-color: rgba(255,255,255,0.08); }
  .card h3 {
    font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
    color: var(--text2); margin-bottom: 10px; display: flex; align-items: center; gap: 6px;
  }
  .card h3 .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }

  /* Upload zone */
  .upload-zone {
    border: 2px dashed var(--border); border-radius: var(--radius);
    padding: 28px 20px; text-align: center; cursor: pointer;
    transition: all 0.3s; background: rgba(233,69,96,0.02);
  }
  .upload-zone:hover { border-color: var(--accent); background: rgba(233,69,96,0.06); transform: scale(1.01); }
  .upload-zone .icon { font-size: 32px; margin-bottom: 6px; }
  .upload-zone p { color: var(--text2); font-size: 13px; }
  .upload-zone .hl { color: var(--accent); font-weight: 600; }

  /* Video info rows */
  .info-row { display: flex; justify-content: space-between; padding: 4px 0; color: var(--text2); font-size: 12px; }
  .info-row span:last-child { color: var(--text); font-weight: 500; }

  /* Form elements */
  select, input[type=text] {
    padding: 7px 10px; background: rgba(255,255,255,0.04);
    border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; font-size: 12px; width: 100%;
    font-family: inherit; transition: border-color 0.2s;
  }
  select:focus, input[type=text]:focus {
    outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(233,69,96,0.1);
  }
  input[type=text] { margin-top: 4px; }

  .setting-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 7px 0;
  }
  .setting-row label { font-size: 12px; color: var(--text2); white-space: nowrap; }
  .setting-row .val { font-size: 11px; color: var(--accent); min-width: 24px; text-align: right; }

  input[type=range] {
    width: 100%; height: 4px; -webkit-appearance: none; appearance: none;
    background: var(--border); border-radius: 2px; outline: none; margin: 6px 0;
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 16px; height: 16px;
    background: var(--accent); border-radius: 50%; cursor: pointer;
    box-shadow: 0 0 6px rgba(233,69,96,0.4);
  }

  /* Toggle switch */
  .toggle {
    width: 42px; height: 23px; background: var(--border); border-radius: 12px;
    position: relative; cursor: pointer; transition: 0.3s; flex-shrink: 0;
  }
  .toggle.on { background: var(--accent); box-shadow: 0 0 8px rgba(233,69,96,0.3); }
  .toggle::after {
    content: ''; width: 17px; height: 17px; background: #fff; border-radius: 50%;
    position: absolute; top: 3px; left: 3px; transition: 0.3s;
  }
  .toggle.on::after { left: 22px; }

  /* Buttons */
  .btn {
    padding: 10px 14px; border: 1px solid var(--border); border-radius: 7px;
    background: rgba(255,255,255,0.04); color: var(--text); cursor: pointer;
    font-size: 13px; font-weight: 500; transition: all 0.2s; text-align: center;
    width: 100%; font-family: inherit;
  }
  .btn:hover { background: rgba(233,69,96,0.12); border-color: rgba(233,69,96,0.4); transform: translateY(-1px); }
  .btn.accent {
    background: linear-gradient(135deg, var(--accent), #c0392b); border-color: var(--accent);
    color: #fff; font-weight: 600; box-shadow: 0 2px 8px rgba(233,69,96,0.25);
  }
  .btn.accent:hover { box-shadow: 0 4px 16px rgba(233,69,96,0.4); transform: translateY(-1px); }
  .btn:disabled { opacity: 0.35; cursor: not-allowed; pointer-events: none; transform: none !important; }
  .btn-sm {
    padding: 5px 12px; font-size: 11px; width: auto; border-radius: 5px;
  }

  /* Progress */
  .progress-wrap { padding: 4px 0; }
  .progress-bar {
    width: 100%; height: 5px; background: var(--border); border-radius: 3px; overflow: hidden;
  }
  .progress-bar .fill {
    height: 100%; background: linear-gradient(90deg, var(--accent), #ff6b6b, #f39c12);
    background-size: 200% 100%; animation: shimmer 2s linear infinite;
    transition: width 0.5s; width: 0%; border-radius: 3px;
  }
  @keyframes shimmer { 0%{background-position:200% 0} 100%{background-position:-200% 0} }

  /* Stats grid */
  .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 4px; }
  .stat-card {
    background: rgba(255,255,255,0.03); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px 8px; text-align: center;
    transition: border-color 0.2s;
  }
  .stat-card:hover { border-color: rgba(233,69,96,0.2); }
  .stat-card .val { font-size: 22px; font-weight: 700; color: var(--accent); }
  .stat-card .lbl { font-size: 10px; color: var(--text2); margin-top: 3px; text-transform: uppercase; }

  /* Main area */
  .empty-state {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 300px; color: var(--text2); gap: 12px;
  }
  .empty-state .icon { font-size: 48px; opacity: 0.4; }

  /* Video preview */
  .preview-video { max-width: 100%; max-height: 340px; border-radius: var(--radius); }
  .preview-meta { color: var(--text2); font-size: 12px; margin-top: 8px; text-align: center; }

  /* Frame grid */
  .frame-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }
  .frame-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    overflow: hidden; transition: transform 0.2s, box-shadow 0.2s;
  }
  .frame-card:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.4); }
  .frame-card img { width: 100%; display: block; }
  .frame-card .info { padding: 8px 10px; font-size: 11px; color: var(--text2); display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .tag { display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 10px; font-weight: 600; }
  .tag.face { background: rgba(46,204,113,0.18); color: #2ecc71; }
  .tag.brand { background: rgba(233,69,96,0.18); color: #e94560; }
  .tag.clean { background: rgba(255,255,255,0.06); color: var(--text2); }

  /* Mashup specific */
  .video-list { max-height: 180px; overflow-y: auto; }
  .video-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.03); font-size: 11px;
  }
  .video-item .name { color: var(--text); max-width: 140px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .video-item .meta { color: var(--text2); flex-shrink: 0; }

  .download-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.04);
    transition: background 0.15s;
  }
  .download-item:hover { background: rgba(255,255,255,0.02); }
  .download-item .fname { color: var(--text); font-size: 12px; }
  .download-item .fsize { color: var(--text2); font-size: 11px; margin: 0 10px; flex-shrink: 0; }

  /* Toast */
  .toast {
    position: fixed; bottom: 24px; right: 24px; background: var(--success); color: #000;
    padding: 14px 24px; border-radius: 10px; font-size: 13px; font-weight: 600;
    z-index: 999; animation: slideUp 0.35s ease;
    box-shadow: 0 4px 20px rgba(46,204,113,0.3);
  }
  @keyframes slideUp { from { transform: translateY(24px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }

  /* Status indicator */
  .status-bar {
    display: flex; align-items: center; gap: 8px; padding: 8px 12px;
    border-radius: var(--radius); font-size: 12px; margin-top: auto;
    background: rgba(255,255,255,0.02); border: 1px solid var(--border);
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .status-dot.idle { background: var(--text2); }
  .status-dot.busy { background: var(--warning); animation: pulse 1s infinite; }
  .status-dot.done { background: var(--success); }
  .status-dot.error { background: var(--accent); }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

  /* Section dividers */
  .step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 20px; height: 20px; border-radius: 50%;
    background: linear-gradient(135deg, var(--accent), #c0392b);
    color: #fff; font-size: 11px; font-weight: 700; margin-right: 4px;
  }

  /* Responsive */
  @media (max-width: 800px) {
    .layout { flex-direction: column; }
    .sidebar { width: 100%; min-width: 100%; max-height: 45vh; }
    .main { height: 55vh; }
  }
</style>
</head>
<body>

<header>
  <span style="font-size:22px;">🎬</span>
  <h1>视频号去重处理工具</h1>
  <span class="badge">v2.0</span>
  <span style="margin-left:auto;font-size:11px;color:var(--text2);">
    人脸模糊 · 品牌检测 · 片尾轮播 · 多源混剪
  </span>
</header>

<div class="layout">
  <aside class="sidebar">
    <!-- 模式切换 -->
    <div class="mode-tabs">
      <button id="tabSingle" class="mode-tab active" onclick="switchMode('single')">📹 单视频处理</button>
      <button id="tabClean" class="mode-tab" onclick="switchMode('clean')">✂️ 纯净片段</button>
      <button id="tabMashup" class="mode-tab" onclick="switchMode('mashup')">🎞 混剪模式</button>
    </div>

    <!-- ====== 单视频面板 ====== -->
    <div id="panelSingle">
      <!-- Step 1: 上传 -->
      <div class="card">
        <h3><span class="step-num">1</span> 上传视频</h3>
        <div class="upload-zone" id="dropZone">
          <div class="icon">📤</div>
          <p>拖放文件或 <span class="hl">点击选择</span></p>
          <p style="font-size:11px;margin-top:4px;">MP4 / AVI / MOV / WebM</p>
        </div>
        <input type="file" id="fileInput" accept="video/*" style="display:none">
      </div>

      <!-- 视频信息 -->
      <div class="card" id="videoInfo" style="display:none;">
        <h3><span class="dot"></span> 视频信息</h3>
        <div id="videoInfoContent"></div>
      </div>

      <!-- Step 2: 设置 -->
      <div class="card" id="settingsBox" style="display:none;">
        <h3><span class="step-num">2</span> 处理设置</h3>
        <div class="setting-row">
          <label>人脸处理</label>
          <select id="faceMode" style="width:140px;">
            <option value="blur">模糊人脸</option>
            <option value="cut">裁剪含人脸片段</option>
            <option value="none">不处理</option>
          </select>
        </div>
        <div class="setting-row">
          <label>品牌包装</label>
          <select id="brandMode" style="width:140px;">
            <option value="none">不检测</option>
            <option value="mark">仅标记</option>
            <option value="cut">裁剪含品牌片段</option>
          </select>
        </div>
        <div class="setting-row">
          <label>场景跳帧</label>
          <div class="toggle on" id="toggleScene" onclick="toggleSwitch('toggleScene')"></div>
        </div>
        <div class="setting-row">
          <label>采样间隔</label>
          <select id="sampleRate" style="width:100px;">
            <option value="5">每5帧</option>
            <option value="10">每10帧</option>
            <option value="30" selected>每30帧 (快速)</option>
            <option value="60">每60帧</option>
          </select>
        </div>
        <div style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);">
          <label style="font-size:12px;color:var(--text2);">片尾轮播图片目录</label>
          <input type="text" id="carouselDir" placeholder="留空则不加轮播">
        </div>
        <div id="carouselSettings" style="display:none;">
          <div class="setting-row" style="margin-top:4px;">
            <label>轮播时长</label>
            <span style="display:flex;align-items:center;gap:6px;">
              <input type="range" min="30" max="7200" value="480" step="30" id="carouselDuration" style="flex:1;"
                oninput="document.getElementById('carouselVal').textContent=this.value+'s';document.getElementById('carouselNum').value=this.value;">
              <input type="number" id="carouselNum" min="30" max="7200" value="480" step="30" style="width:70px;padding:3px 5px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;font-size:12px;"
                onchange="let v=+this.value;this.value=v;document.getElementById('carouselDuration').value=v;document.getElementById('carouselVal').textContent=v+'s';">
              <span class="val" id="carouselVal" style="min-width:50px;">480s</span>
            </span>
          </div>
          <div class="setting-row" style="margin-top:4px;">
            <label>轮播音频</label>
          </div>
          <input type="text" id="carouselAudio" placeholder="留空则静音 (服务端路径)" style="width:100%;box-sizing:border-box;">
        </div>
        <div class="setting-row" style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);">
          <label>硬件编码 (AMF/NVENC)</label>
          <div class="toggle on" id="toggleHW" onclick="toggleSwitch('toggleHW')"></div>
        </div>
        <div class="setting-row">
          <label>导出到剪映草稿</label>
          <div class="toggle" id="toggleCapcut" onclick="toggleSwitch('toggleCapcut')"></div>
        </div>
      </div>

      <!-- 分析结果 -->
      <div class="card" id="statsBox" style="display:none;">
        <h3><span class="dot"></span> 分析结果</h3>
        <div class="stats-grid">
          <div class="stat-card"><div class="val" id="statFaces">-</div><div class="lbl">人脸(s)</div></div>
          <div class="stat-card"><div class="val" id="statBrands">-</div><div class="lbl">品牌(s)</div></div>
          <div class="stat-card"><div class="val" id="statKeep">-</div><div class="lbl">保留(s)</div></div>
        </div>
      </div>

      <!-- Step 3: 操作 -->
      <button class="btn accent" id="btnAnalyze" disabled>🔍 分析视频</button>
      <button class="btn" id="btnPreview" disabled>🖼 查看检测帧</button>
      <button class="btn accent" id="btnProcess" disabled>⚡ 开始处理</button>

      <!-- 单视频下载 -->
      <div class="card" id="singleDownloadBox" style="display:none;">
        <h3><span class="dot"></span> 处理完成</h3>
        <a id="singleDownloadLink" href="#" class="btn accent btn-sm" style="display:inline-block;width:auto;">📥 下载成品</a>
      </div>

    </div>

    <!-- ====== 纯净片段面板 ====== -->
    <div id="panelClean" style="display:none;">
      <!-- Step 0: 本地目录（跳过上传） -->
      <div class="card">
        <h3><span class="step-num">⚡</span> 本地目录（直接扫描，无需上传）</h3>
        <div style="display:flex;gap:8px;">
          <input type="text" id="cleanDir" placeholder="例如: F:\素材\视频" style="flex:1;">
          <button class="btn accent btn-sm" id="btnCleanScan" style="width:auto;white-space:nowrap;">📂 扫描目录</button>
        </div>
        <p id="cleanScanHint" style="font-size:11px;color:var(--text2);margin-top:4px;">输入本地视频文件夹路径，一键扫描，零等待</p>
      </div>

      <!-- Step 1: 上传 -->
      <div class="card">
        <h3><span class="step-num">1</span> 上传视频</h3>
        <div class="upload-zone" id="cleanDropZone">
          <div class="icon">📤</div>
          <p>拖放文件或 <span class="hl">点击选择</span>（可多选）</p>
          <p style="font-size:11px;margin-top:4px;">MP4 / AVI / MOV / WebM</p>
        </div>
        <input type="file" id="cleanFileInput" accept="video/*" multiple style="display:none">
      </div>

      <!-- 视频信息 -->
      <div class="card" id="cleanVideoInfo" style="display:none;">
        <h3><span class="dot"></span> 已导入 <span id="cleanVideoCount">0</span> 条视频</h3>
        <div id="cleanVideoList"></div>
      </div>

      <!-- Step 2: 设置 -->
      <div class="card" id="cleanSettingsBox" style="display:none;">
        <h3><span class="step-num">2</span> 处理设置</h3>
        <div class="setting-row">
          <label>人脸处理</label>
          <select id="cleanFaceMode" style="width:140px;">
            <option value="cut" selected>裁剪含人脸片段</option>
            <option value="blur">模糊人脸</option>
            <option value="none">不处理</option>
          </select>
        </div>
        <div class="setting-row">
          <label>品牌包装</label>
          <select id="cleanBrandMode" style="width:140px;">
            <option value="none">不检测</option>
            <option value="mark">仅标记</option>
            <option value="cut">裁剪含品牌片段</option>
          </select>
        </div>
        <div class="setting-row">
          <label>场景跳帧</label>
          <div class="toggle on" id="toggleCleanScene" onclick="toggleSwitch('toggleCleanScene')"></div>
        </div>
        <div class="setting-row">
          <label>采样间隔</label>
          <select id="cleanSampleRate" style="width:100px;">
            <option value="5">每5帧</option>
            <option value="10">每10帧</option>
            <option value="30" selected>每30帧 (快速)</option>
            <option value="60">每60帧</option>
          </select>
        </div>
        <div class="setting-row">
          <label>最小时长</label>
          <select id="cleanMinDur" style="width:100px;">
            <option value="0.3">0.3秒</option>
            <option value="0.5" selected>0.5秒</option>
            <option value="1.0">1秒</option>
            <option value="2.0">2秒</option>
          </select>
        </div>
        <div class="setting-row" style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);">
          <label>硬件编码 (AMF/NVENC)</label>
          <div class="toggle on" id="toggleCleanHW" onclick="toggleSwitch('toggleCleanHW')"></div>
        </div>
        <div class="setting-row">
          <label>导出到剪映草稿</label>
          <div class="toggle" id="toggleCleanCapcut" onclick="toggleSwitch('toggleCleanCapcut')"></div>
        </div>
      </div>

      <!-- Step 3: 操作 -->
      <button class="btn" id="btnCleanPreview" disabled>🖼 预览检测帧</button>
      <button class="btn accent" id="btnCleanProcess" disabled>⚡ 导出纯净片段</button>

      <!-- 片段下载 -->
      <div class="card" id="cleanDownloadBox" style="display:none;">
        <h3><span class="dot"></span> 导出完成 - <span id="cleanSegmentCount">0</span> 个片段</h3>
        <div id="cleanDownloadList"></div>
        <a id="cleanZipLink" href="#" class="btn accent btn-sm" style="display:inline-block;width:auto;margin-top:8px;">📦 打包下载全部 (ZIP)</a>
      </div>
    </div>

    <!-- ====== 混剪面板 ====== -->
    <div id="panelMashup" style="display:none;">
      <!-- Step 1: 扫描 -->
      <div class="card">
        <h3><span class="step-num">1</span> 素材目录</h3>
        <input type="text" id="mashupDir" placeholder="例如: F:\测试">
      </div>
      <button class="btn accent" id="btnMashupScan">🔍 扫描目录</button>

      <!-- 视频列表 -->
      <div class="card" id="mashupVideoList" style="display:none;">
        <h3><span class="dot"></span> 找到 <span id="mashupVideoCount">0</span> 个视频</h3>
        <div class="video-list" id="mashupVideoItems"></div>
      </div>

      <!-- Step 2: 设置 -->
      <div class="card" id="mashupSettings" style="display:none;">
        <h3><span class="step-num">2</span> 混剪设置</h3>
        <div class="setting-row">
          <label>人脸处理</label>
          <select id="mashupFaceMode" style="width:140px;">
            <option value="blur">模糊人脸</option>
            <option value="cut">裁剪含人脸片段</option>
            <option value="none">不处理</option>
          </select>
        </div>
        <div class="setting-row">
          <label>去掉品牌LOGO</label>
          <div class="toggle on" id="toggleMashupBrand" onclick="toggleSwitch('toggleMashupBrand')"></div>
        </div>
        <div class="setting-row">
          <label>场景跳帧</label>
          <div class="toggle on" id="toggleMashupScene" onclick="toggleSwitch('toggleMashupScene')"></div>
        </div>
        <div class="setting-row">
          <label>采样间隔</label>
          <select id="mashupSampleRate" style="width:100px;">
            <option value="5">每5帧</option>
            <option value="10">每10帧</option>
            <option value="30" selected>每30帧 (快速)</option>
            <option value="60">每60帧</option>
          </select>
        </div>
        <div class="setting-row">
          <label>硬件编码 (AMF/NVENC)</label>
          <div class="toggle on" id="toggleMashupHW" onclick="toggleSwitch('toggleMashupHW')"></div>
        </div>
        <div class="setting-row">
          <label>导出到剪映</label>
          <div class="toggle" id="toggleMashupCapcut" onclick="toggleSwitch('toggleMashupCapcut')"></div>
        </div>
        <div style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);">
          <label style="font-size:12px;color:var(--text2);">片尾轮播图片目录</label>
          <input type="text" id="mashupCarouselDir" placeholder="留空则不加轮播">
        </div>
        <div id="mashupCarouselSettings" style="display:none;">
          <div class="setting-row" style="margin-top:4px;">
            <label>轮播时长</label>
            <span style="display:flex;align-items:center;gap:6px;">
              <input type="range" min="30" max="7200" value="120" step="30" id="mashupCarouselDuration" style="flex:1;"
                oninput="document.getElementById('mashupCarouselVal').textContent=this.value+'s';document.getElementById('mashupCarouselNum').value=this.value;">
              <input type="number" id="mashupCarouselNum" min="30" max="7200" value="120" step="30" style="width:70px;padding:3px 5px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;font-size:12px;"
                onchange="let v=+this.value;this.value=v;document.getElementById('mashupCarouselDuration').value=v;document.getElementById('mashupCarouselVal').textContent=v+'s';">
              <span class="val" id="mashupCarouselVal" style="min-width:50px;">120s</span>
            </span>
          </div>
          <div class="setting-row" style="margin-top:4px;">
            <label>轮播音频</label>
          </div>
          <input type="text" id="mashupCarouselAudio" placeholder="留空则静音 (服务端路径)" style="width:100%;box-sizing:border-box;">
        </div>
        <div style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border);">
          <div class="setting-row">
            <label>输出数量</label>
            <span class="val" id="mashupCountVal">8</span>
          </div>
          <input type="range" min="1" max="20" value="8" step="1" id="mashupCount"
            oninput="document.getElementById('mashupCountVal').textContent=this.value">
          <div class="setting-row">
            <label>最小时长</label>
            <span class="val" id="mashupMinVal">15s</span>
          </div>
          <input type="range" min="10" max="120" value="15" step="5" id="mashupMinDur"
            oninput="document.getElementById('mashupMinVal').textContent=this.value+'s'">
          <div class="setting-row">
            <label>最大时长</label>
            <span style="display:flex;align-items:center;gap:6px;">
              <input type="range" min="20" max="7200" value="180" step="60" id="mashupMaxDur" style="flex:1;"
                oninput="document.getElementById('mashupMaxVal').textContent=this.value+'s';document.getElementById('mashupMaxNum').value=this.value;">
              <input type="number" id="mashupMaxNum" min="20" max="7200" value="180" step="60" style="width:70px;padding:3px 5px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;font-size:12px;"
                onchange="let v=+this.value;this.value=v;document.getElementById('mashupMaxDur').value=v;document.getElementById('mashupMaxVal').textContent=v+'s';">
              <span class="val" id="mashupMaxVal" style="min-width:50px;">180s</span>
            </span>
          </div>
        </div>
      </div>

      <!-- Step 3: 分析 -->
      <button class="btn accent" id="btnMashupAnalyze" style="display:none;">📊 分析所有视频</button>

      <!-- 分析结果 -->
      <div class="card" id="mashupStatsBox" style="display:none;">
        <h3><span class="dot"></span> 分析摘要</h3>
        <div class="stats-grid">
          <div class="stat-card"><div class="val" id="mashupStatSegs">-</div><div class="lbl">可用片段</div></div>
          <div class="stat-card"><div class="val" id="mashupStatGood">-</div><div class="lbl">可用(s)</div></div>
          <div class="stat-card"><div class="val" id="mashupStatSrcs">-</div><div class="lbl">源个数</div></div>
        </div>
        <div class="video-list" id="mashupPerVideo" style="margin-top:8px;"></div>
      </div>

      <!-- Step 4: 生成 -->
      <button class="btn accent" id="btnMashupGenerate" style="display:none;">⚡ 生成混剪</button>

      <!-- 输出下载 -->
      <div class="card" id="mashupDownloadBox" style="display:none;">
        <h3><span class="dot"></span> 混剪输出</h3>
        <div id="mashupDownloadList"></div>
      </div>
    </div>

    <!-- 底部: 进度 + 状态 -->
    <div style="margin-top:auto;">
      <div class="progress-wrap" id="progressBar" style="display:none;">
        <div class="progress-bar"><div class="fill" id="progressFill"></div></div>
      </div>
      <div class="status-bar" id="statusBar">
        <span class="status-dot idle" id="statusDot"></span>
        <span id="statusMsg" style="flex:1;">就绪</span>
      </div>
    </div>
  </aside>

  <!-- ====== 主区域 ====== -->
  <main class="main">
    <div id="previewArea" class="empty-state">
      <div class="icon">🎬</div>
      <p>上传视频或选择混剪模式开始</p>
    </div>
    <div class="frame-grid" id="frameGrid"></div>
  </main>
</div>

<script>
const SID = Math.random().toString(36).slice(2);
let videoInfo = null;
let currentMode = 'single';
let pollTimer = null;

// ========== 模式切换 ==========
function switchMode(mode) {
  currentMode = mode;
  document.getElementById('tabSingle').classList.toggle('active', mode==='single');
  document.getElementById('tabClean').classList.toggle('active', mode==='clean');
  document.getElementById('tabMashup').classList.toggle('active', mode==='mashup');
  document.getElementById('panelSingle').style.display = mode==='single' ? 'block' : 'none';
  document.getElementById('panelClean').style.display = mode==='clean' ? 'block' : 'none';
  document.getElementById('panelMashup').style.display = mode==='mashup' ? 'block' : 'none';
  const icons = {single:'🎬', clean:'✂️', mashup:'🎞'};
  const hints = {single:'上传视频开始处理', clean:'上传视频，导出无人脸的纯净片段', mashup:'输入素材目录开始混剪'};
  document.getElementById('previewArea').innerHTML = `<div class="empty-state"><div class="icon">${icons[mode]}</div><p>${hints[mode]}</p></div>`;
  document.getElementById('frameGrid').innerHTML = '';
  document.getElementById('progressBar').style.display = 'none';
  setStatus('就绪', 'idle');
}

// ========== 状态 ==========
function setStatus(msg, cls) {
  document.getElementById('statusMsg').textContent = msg;
  document.getElementById('statusDot').className = 'status-dot ' + (cls||'idle');
}

// ========== 上传 ==========
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
dropZone.onclick = () => fileInput.click();
fileInput.onchange = e => { if(e.target.files[0]) upload(e.target.files[0]); };
dropZone.ondragover = e => { e.preventDefault(); dropZone.style.borderColor='var(--accent)'; };
dropZone.ondragleave = () => { dropZone.style.borderColor='var(--border)'; };
dropZone.ondrop = e => {
  e.preventDefault(); dropZone.style.borderColor='var(--border)';
  if(e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
};

async function upload(file) {
  const fd = new FormData();
  fd.append('video', file);
  fd.append('sid', SID);

  setStatus('上传中...', 'busy');
  const r = await fetch('/api/upload', {method:'POST', body:fd});
  const data = await r.json();

  if(data.ok) {
    videoInfo = data;
    showVideoInfo(data);
    document.getElementById('btnAnalyze').disabled = false;
    document.getElementById('btnPreview').disabled = false;
    document.getElementById('settingsBox').style.display = 'block';
    setStatus('上传完成', 'done');
    document.getElementById('previewArea').innerHTML =
      `<video class="preview-video" src="${URL.createObjectURL(file)}" controls></video>
       <div class="preview-meta">${data.filename} | ${data.duration}s | ${data.width}x${data.height} | ${data.fps}fps</div>`;
    document.getElementById('frameGrid').innerHTML = '';
  } else {
    setStatus('上传失败: ' + data.error, 'error');
  }
}

function showVideoInfo(d) {
  document.getElementById('videoInfo').style.display = 'block';
  document.getElementById('videoInfoContent').innerHTML = `
    <div class="info-row"><span>文件名</span><span>${d.filename}</span></div>
    <div class="info-row"><span>时长</span><span>${d.duration} 秒</span></div>
    <div class="info-row"><span>帧率 / 帧数</span><span>${d.fps} fps / ${d.frames}</span></div>
    <div class="info-row"><span>分辨率</span><span>${d.width} × ${d.height}</span></div>`;
}

// 轮播目录显示/隐藏相关设置
document.getElementById('carouselDir').addEventListener('input', function() {
  document.getElementById('carouselSettings').style.display = this.value.trim() ? 'block' : 'none';
});
document.getElementById('mashupCarouselDir').addEventListener('input', function() {
  document.getElementById('mashupCarouselSettings').style.display = this.value.trim() ? 'block' : 'none';
});
// ========== 开关 ==========
function toggleSwitch(id) {
  document.getElementById(id).classList.toggle('on');
}
function isOn(id) { return document.getElementById(id).classList.contains('on'); }

// ========== 单视频: 分析 ==========
document.getElementById('btnAnalyze').onclick = async () => {
  document.getElementById('btnAnalyze').disabled = true;
  document.getElementById('btnPreview').disabled = true;
  setStatus('分析中...', 'busy');
  document.getElementById('statsBox').style.display = 'none';

  const brandMode = document.getElementById('brandMode').value;
  const r = await fetch('/api/analyze', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      sample_rate: parseInt(document.getElementById('sampleRate').value),
      use_scene: isOn('toggleScene'),
      face_mode: document.getElementById('faceMode').value,
      cut_brands: brandMode === 'cut',
    })
  });
  const data = await r.json();
  if(data.ok) {
    document.getElementById('statsBox').style.display = 'block';
    document.getElementById('statFaces').textContent = Math.round(data.stats.face_sec||0);
    document.getElementById('statBrands').textContent = Math.round(data.stats.brand_sec||0);
    document.getElementById('statKeep').textContent = Math.round(data.stats.good||0);
    document.getElementById('btnProcess').disabled = false;
    document.getElementById('btnPreview').disabled = false;
    setStatus(`分析完成: ${Math.round(data.stats.good)}s 可用`, 'done');
  } else {
    setStatus('分析失败', 'error');
  }
  document.getElementById('btnAnalyze').disabled = false;
};

// ========== 单视频: 预览 ==========
document.getElementById('btnPreview').onclick = async () => {
  document.getElementById('btnPreview').disabled = true;
  setStatus('提取检测帧...', 'busy');

  const r = await fetch('/api/preview-frames', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ sid: SID, count: 12 })
  });
  const data = await r.json();
  if(data.ok) {
    const grid = document.getElementById('frameGrid');
    grid.innerHTML = data.frames.map(f => `
      <div class="frame-card">
        <img src="${f.image}" alt="t=${f.timestamp}s" loading="lazy">
        <div class="meta">
          <strong>${f.timestamp}s</strong>
          ${f.has_face ? '<span class="tag face">👤 人脸×'+f.faces+'</span>' : ''}
          ${f.has_brand ? f.brands.map(b => `<span class="tag brand">📦 ${b.name}</span>`).join('') : ''}
          ${!f.has_face && !f.has_brand ? '<span class="tag clean">✅</span>' : ''}
        </div>
      </div>
    `).join('');
    document.getElementById('previewArea').innerHTML = '';
    setStatus(`显示 ${data.frames.length} 帧`, 'done');
  }
  document.getElementById('btnPreview').disabled = false;
};

// ========== 单视频: 处理 ==========
document.getElementById('btnProcess').onclick = async () => {
  document.getElementById('btnProcess').disabled = true;
  document.getElementById('progressBar').style.display = 'block';
  document.getElementById('progressFill').style.width = '0%';
  setStatus('开始处理...', 'busy');

  const r = await fetch('/api/process', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      carousel_dir: document.getElementById('carouselDir').value.trim() || null,
      carousel_audio: document.getElementById('carouselAudio').value.trim() || null,
      carousel_duration: parseInt(document.getElementById('carouselDuration').value),
      capcut: isOn('toggleCapcut'),
      use_hw: isOn('toggleHW'),
      export_mode: 'merge',
    })
  });
  const data = await r.json();
  if(data.ok) startPolling('single');
};

// ========== 纯净片段: 上传 ==========
const cleanDropZone = document.getElementById('cleanDropZone');
const cleanFileInput = document.getElementById('cleanFileInput');
cleanDropZone.onclick = () => cleanFileInput.click();
cleanFileInput.onchange = e => { if(e.target.files.length) cleanUpload(e.target.files); };
cleanDropZone.ondragover = e => { e.preventDefault(); cleanDropZone.style.borderColor='var(--accent)'; };
cleanDropZone.ondragleave = () => { cleanDropZone.style.borderColor='var(--border)'; };
cleanDropZone.ondrop = e => {
  e.preventDefault(); cleanDropZone.style.borderColor='var(--border)';
  if(e.dataTransfer.files.length) cleanUpload(e.dataTransfer.files);
};

// ========== 纯净片段: 本地目录扫描 ==========
document.getElementById('btnCleanScan').onclick = async () => {
  const dir = document.getElementById('cleanDir').value.trim();
  if (!dir) { setStatus('请输入目录路径', 'error'); return; }
  document.getElementById('btnCleanScan').disabled = true;
  setStatus('扫描目录中...', 'busy');
  const r = await fetch('/api/clean/scan', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ sid: SID, directory: dir })
  });
  const data = await r.json();
  if (data.ok) {
    document.getElementById('cleanVideoInfo').style.display = 'block';
    document.getElementById('cleanVideoCount').textContent = data.count;
    document.getElementById('cleanVideoList').innerHTML = data.videos.map((v, i) =>
      `<div class="download-item">
        <span class="fname">📹 ${v.name}</span>
        <span class="fsize">${v.w}×${v.h} ${v.dur}s ${v.fps}fps</span>
        <span class="tag clean">本地</span>
      </div>`
    ).join('');
    document.getElementById('cleanSettingsBox').style.display = 'block';
    document.getElementById('btnCleanPreview').disabled = false;
    document.getElementById('btnCleanProcess').disabled = false;
    document.getElementById('cleanDownloadBox').style.display = 'none';
    document.getElementById('cleanScanHint').textContent = `已扫描 ${data.count} 条视频，可跳过上传直接处理`;
    setStatus(`已导入 ${data.count} 条视频（本地目录）`, 'done');
  } else {
    setStatus('扫描失败: ' + (data.error || '未知'), 'error');
  }
  document.getElementById('btnCleanScan').disabled = false;
};

async function cleanUpload(files) {
  const fileList = Array.from(files);
  document.getElementById('cleanVideoInfo').style.display = 'block';
  document.getElementById('cleanVideoCount').textContent = '...';
  document.getElementById('cleanVideoList').innerHTML = '<p>正在上传...</p>';
  setStatus(`上传 ${fileList.length} 个文件...`, 'busy');

  let uploaded = 0;
  for (const file of fileList) {
    const fd = new FormData();
    fd.append('video', file);
    fd.append('sid', SID);
    fd.append('mode', 'clean');
    const r = await fetch('/api/upload', {method:'POST', body:fd});
    const data = await r.json();
    if (data.ok) uploaded++;
    else console.error('上传失败:', file.name, data.error);
  }

  // 获取已上传的视频列表
  const r2 = await fetch('/api/clean/videos?sid=' + SID);
  const listData = await r2.json();
  if (listData.ok && listData.videos.length > 0) {
    document.getElementById('cleanVideoCount').textContent = listData.videos.length;
    document.getElementById('cleanVideoList').innerHTML = listData.videos.map((v, i) =>
      `<div class="download-item">
        <span class="fname">📹 ${v.name}</span>
        <span class="fsize">${v.w}×${v.h} ${v.dur}s ${v.fps}fps</span>
        <span class="tag clean">已就绪</span>
      </div>`
    ).join('');
    document.getElementById('cleanSettingsBox').style.display = 'block';
    document.getElementById('btnCleanPreview').disabled = false;
    document.getElementById('btnCleanProcess').disabled = false;
    document.getElementById('cleanDownloadBox').style.display = 'none';
    setStatus(`已导入 ${listData.videos.length} 条视频`, 'done');
  } else {
    setStatus('上传失败', 'error');
  }
}

// ========== 纯净片段: 预览 ==========
document.getElementById('btnCleanPreview').onclick = async () => {
  document.getElementById('btnCleanPreview').disabled = true;
  setStatus('提取检测帧...', 'busy');
  const brandMode = document.getElementById('cleanBrandMode').value;
  const faceMode = document.getElementById('cleanFaceMode').value;
  const r = await fetch('/api/preview-frames', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      count: 12,
      sample_rate: parseInt(document.getElementById('cleanSampleRate').value),
      use_scene: isOn('toggleCleanScene'),
      face_mode: faceMode,
      cut_brands: brandMode === 'cut',
    })
  });
  const data = await r.json();
  if(data.ok && data.frames.length > 0) {
    document.getElementById('frameGrid').innerHTML = data.frames.map(f =>
      `<div class="frame-card">
        <img src="${f.data_url}" style="width:100%;border-radius:6px;">
        <div class="info">
          <strong>${f.timestamp}s</strong>
          ${f.has_face ? '<span class="tag face">👤 人脸×'+f.faces+'</span>' : ''}
          ${f.has_brand ? f.brands.map(b => `<span class="tag brand">📦 ${b.name}</span>`).join('') : ''}
          ${!f.has_face && !f.has_brand ? '<span class="tag clean">✅ 干净</span>' : ''}
        </div>
      </div>`
    ).join('');
    document.getElementById('previewArea').innerHTML = '';
    setStatus(`显示 ${data.frames.length} 帧`, 'done');
  } else {
    setStatus('请先扫描或上传视频', 'error');
  }
  document.getElementById('btnCleanPreview').disabled = false;
};

// ========== 纯净片段: 处理 ==========
document.getElementById('btnCleanProcess').onclick = async () => {
  document.getElementById('btnCleanProcess').disabled = true;
  document.getElementById('progressBar').style.display = 'block';
  document.getElementById('progressFill').style.width = '0%';
  setStatus('批量导出纯净片段...', 'busy');
  const brandMode = document.getElementById('cleanBrandMode').value;
  const faceMode = document.getElementById('cleanFaceMode').value;
  const r = await fetch('/api/process', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      export_mode: 'segments',
      batch: true,
      use_hw: isOn('toggleCleanHW'),
      sample_rate: parseInt(document.getElementById('cleanSampleRate').value),
      use_scene: isOn('toggleCleanScene'),
      cut_brands: brandMode === 'cut',
      face_mode: faceMode,
      min_dur: parseFloat(document.getElementById('cleanMinDur').value),
      capcut: isOn('toggleCleanCapcut'),
    })
  });
  const data = await r.json();
  if(data.ok) startPolling('clean');
};

// ========== 纯净片段: 下载列表 ==========
async function showCleanDownloads() {
  const r = await fetch('/api/segments/list?sid=' + SID);
  const data = await r.json();
  if (data.ok && data.files.length > 0) {
    document.getElementById('cleanDownloadBox').style.display = 'block';
    document.getElementById('cleanSegmentCount').textContent = data.files.length;
    document.getElementById('cleanDownloadList').innerHTML = data.files.map(f =>
      `<div class="download-item">
        <span class="fname">🎬 ${f.name}</span>
        <span class="fsize">${f.duration}s / ${f.size_mb} MB</span>
        <a href="/api/segments/download/${f.index}?sid=${SID}" class="btn btn-sm accent">📥 下载</a>
      </div>`
    ).join('');
    document.getElementById('cleanZipLink').href = '/api/segments/zip?sid=' + SID;
  }
}

// ========== 轮询 ==========
function startPolling(mode) {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(() => pollStatus(mode), 1500);
}

async function pollStatus(mode) {
  try {
    const r = await fetch('/api/status?sid=' + SID);
    const data = await r.json();
    document.getElementById('progressFill').style.width = data.progress + '%';
    if (data.message) setStatus(data.message, 'busy');

    if (data.status === 'done') {
      setStatus('完成!', 'done');
      document.getElementById('progressBar').style.display = 'none';
      if (mode === 'single') {
        document.getElementById('btnProcess').disabled = false;
        document.getElementById('singleDownloadBox').style.display = 'block';
        document.getElementById('singleDownloadLink').href = '/api/download?sid=' + SID;
        showToast('处理完成！');
      } else if (mode === 'clean') {
        document.getElementById('btnCleanProcess').disabled = false;
        showCleanDownloads();
        showToast('片段导出完成！');
      } else if (mode === 'mashup') {
        document.getElementById('btnMashupGenerate').disabled = false;
        showMashupDownloads();
        showToast('混剪完成！');
      }
    } else if (data.status === 'error') {
      setStatus('错误: ' + data.message, 'error');
      document.getElementById('btnProcess').disabled = false;
      document.getElementById('btnCleanProcess').disabled = false;
      document.getElementById('btnMashupGenerate').disabled = false;
    } else {
      startPolling(mode);
    }
  } catch(e) {
    startPolling(mode);
  }
}

// ========== 混剪: 扫描 ==========
document.getElementById('btnMashupScan').onclick = async () => {
  const dir = document.getElementById('mashupDir').value.trim();
  if (!dir) { setStatus('请输入目录路径', 'error'); return; }
  document.getElementById('btnMashupScan').disabled = true;
  setStatus('扫描中...', 'busy');

  const r = await fetch('/api/mashup/scan', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ sid: SID, directory: dir })
  });
  const data = await r.json();
  if (data.ok) {
    document.getElementById('mashupVideoList').style.display = 'block';
    document.getElementById('mashupVideoCount').textContent = data.count;
    document.getElementById('mashupVideoItems').innerHTML = data.videos.map(v =>
      `<div class="video-item">
        <span class="name" title="${v.stem}">${v.stem}</span>
        <span class="meta">${v.w}×${v.h} ${v.dur}s ${v.fps}fps</span>
      </div>`
    ).join('');
    document.getElementById('mashupSettings').style.display = 'block';
    document.getElementById('btnMashupAnalyze').style.display = 'block';
    document.getElementById('mashupStatsBox').style.display = 'none';
    document.getElementById('btnMashupGenerate').style.display = 'none';
    document.getElementById('mashupDownloadBox').style.display = 'none';
    document.getElementById('previewArea').innerHTML = '';
    document.getElementById('frameGrid').innerHTML = '';
    // 自动填入检测到的图片和音频
    if (data.auto_carousel_dir) {
      document.getElementById('mashupCarouselDir').value = data.auto_carousel_dir;
      document.getElementById('mashupCarouselSettings').style.display = 'block';
    }
    if (data.auto_carousel_audio) {
      document.getElementById('mashupCarouselAudio').value = data.auto_carousel_audio;
    }
    let statusMsg = `扫描完成: ${data.count} 个视频`;
    if (data.auto_carousel_dir) statusMsg += ', 检测到图片';
    if (data.auto_carousel_audio) statusMsg += ', 检测到音频';
    setStatus(statusMsg, 'done');
  } else {
    setStatus('扫描失败: ' + data.error, 'error');
  }
  document.getElementById('btnMashupScan').disabled = false;
};

// ========== 混剪: 分析 ==========
document.getElementById('btnMashupAnalyze').onclick = async () => {
  document.getElementById('btnMashupAnalyze').disabled = true;
  setStatus('分析所有视频...（请耐心等待）', 'busy');

  const r = await fetch('/api/mashup/analyze', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      sample_rate: parseInt(document.getElementById('mashupSampleRate').value),
      use_scene: isOn('toggleMashupScene'),
      face_mode: document.getElementById('mashupFaceMode').value,
      cut_brands: isOn('toggleMashupBrand'),
    })
  });
  const data = await r.json();
  if (data.ok) {
    document.getElementById('mashupStatsBox').style.display = 'block';
    document.getElementById('mashupStatSegs').textContent = data.total_segments;
    document.getElementById('mashupStatGood').textContent = Math.round(data.total_good_dur);
    document.getElementById('mashupStatSrcs').textContent = data.per_video.length;
    document.getElementById('mashupPerVideo').innerHTML = data.per_video.map(v =>
      `<div class="video-item">
        <span class="name" title="${v.stem}">${v.stem}</span>
        <span class="meta">${v.n_segments}段 / ${v.good_dur}s可用</span>
      </div>`
    ).join('');

    // 展示视频概览在主区域
    document.getElementById('previewArea').innerHTML =
      `<div class="card" style="max-width:600px;margin:0 auto;">
        <h3><span class="dot"></span> 各视频可用片段分布</h3>
        ${data.per_video.map(v => `
          <div style="margin:8px 0;">
            <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
              <span>${v.stem}</span><span style="color:var(--accent);">${v.good_dur}s / ${v.dur}s</span>
            </div>
            <div style="height:6px;background:var(--border);border-radius:3px;overflow:hidden;">
              <div style="height:100%;width:${(v.good_dur/v.dur*100).toFixed(0)}%;background:var(--accent);border-radius:3px;min-width:2px;"></div>
            </div>
          </div>
        `).join('')}
      </div>`;

    document.getElementById('btnMashupGenerate').style.display = 'block';
    setStatus(`分析完成: ${data.total_segments}片段 ${Math.round(data.total_good_dur)}s`, 'done');
  } else {
    setStatus('分析失败: ' + data.error, 'error');
  }
  document.getElementById('btnMashupAnalyze').disabled = false;
};

// ========== 混剪: 生成 ==========
document.getElementById('btnMashupGenerate').onclick = async () => {
  document.getElementById('btnMashupGenerate').disabled = true;
  document.getElementById('progressBar').style.display = 'block';
  document.getElementById('progressFill').style.width = '0%';
  document.getElementById('mashupDownloadBox').style.display = 'none';
  setStatus('生成混剪方案...', 'busy');

  const carDir = document.getElementById('mashupCarouselDir').value.trim();
  const r = await fetch('/api/mashup/generate', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      sid: SID,
      count: parseInt(document.getElementById('mashupCount').value),
      min_dur: parseInt(document.getElementById('mashupMinDur').value),
      max_dur: parseInt(document.getElementById('mashupMaxDur').value),
      capcut: isOn('toggleMashupCapcut'),
      face_mode: document.getElementById('mashupFaceMode').value,
      sample_rate: parseInt(document.getElementById('mashupSampleRate').value),
      use_scene: isOn('toggleMashupScene'),
      carousel_dir: carDir || null,
      carousel_duration: parseInt(document.getElementById('mashupCarouselDuration').value),
      carousel_audio: document.getElementById('mashupCarouselAudio').value.trim() || null,
      use_hw: isOn('toggleMashupHW'),
    })
  });
  const data = await r.json();
  if (data.ok) startPolling('mashup');
};

async function showMashupDownloads() {
  const r = await fetch('/api/mashup/list?sid=' + SID);
  const data = await r.json();
  if (data.ok && data.outputs.length > 0) {
    document.getElementById('mashupDownloadBox').style.display = 'block';
    document.getElementById('mashupDownloadList').innerHTML = data.outputs.map(o =>
      `<div class="download-item">
        <span class="fname">📄 ${o.name}</span>
        <span class="fsize">${o.size_mb} MB</span>
        <a href="/api/mashup/download/${o.index}?sid=${SID}" class="btn btn-sm accent">下载</a>
      </div>`
    ).join('');

    // 主区域也展示
    document.getElementById('previewArea').innerHTML =
      `<div class="card" style="max-width:600px;margin:0 auto;">
        <h3><span class="dot"></span> 混剪输出 (${data.outputs.length}个)</h3>
        ${data.outputs.map(o => `
          <div class="download-item">
            <span class="fname">🎬 ${o.name}</span>
            <span class="fsize">${o.size_mb} MB</span>
            <a href="/api/mashup/download/${o.index}?sid=${SID}" class="btn btn-sm accent">📥 下载</a>
          </div>
        `).join('')}
      </div>`;
  }
}

function showToast(msg) {
  const t = document.createElement('div');
  t.className = 'toast'; t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => { t.style.opacity='0'; t.style.transition='opacity 0.3s'; setTimeout(()=>t.remove(),300); }, 2500);
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    print("=" * 50)
    print("  视频去重处理 Web 服务")
    print(f"  打开浏览器访问: http://localhost:8888")
    print("=" * 50)
    app.run(host="0.0.0.0", port=8888, debug=False)
