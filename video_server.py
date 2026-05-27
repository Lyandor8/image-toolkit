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
                           render_video, make_carousel, export_to_capcut,
                           MashupGenerator, MASHUP_TARGET_SIZE, MASHUP_TARGET_FPS,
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
    ext = Path(f.filename).suffix or ".mp4"
    path = UPLOAD_DIR / f"{sid}_{int(time.time())}{ext}"
    f.save(str(path))

    s = get_session(sid)
    s["video_path"] = str(path)
    s["status"] = "uploaded"

    # 获取视频信息
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return jsonify({
        "filename": f.filename,
        "duration": round(frames / fps, 1),
        "fps": round(fps, 1),
        "frames": frames,
        "width": w,
        "height": h,
        "ok": True,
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

    s = get_session(sid)
    if not s["video_path"]:
        return jsonify({"error": "请先上传视频"}), 400

    cap = cv2.VideoCapture(s["video_path"])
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

    s = get_session(sid)
    if not s["video_path"]:
        return jsonify({"error": "请先上传视频"}), 400

    face_mode = s.get("face_mode", "blur")

    # 如果还没分析过，先快速分析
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

    # 启动后台处理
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
    })


@app.route("/api/download")
def api_download():
    sid = request.args.get("sid", "default")
    s = get_session(sid)
    if not s["output_path"] or not os.path.exists(s["output_path"]):
        return jsonify({"error": "文件未就绪"}), 404
    return send_file(s["output_path"], as_attachment=True, download_name="processed.mp4")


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

            for i, plan in enumerate(plans):
                fname = f"mashup_{i + 1:02d}.mp4"
                opath = str(Path(output_dir) / fname)
                s["message"] = f"渲染 {i+1}/{len(plans)}: {fname}"
                s["progress"] = int(i / len(plans) * 90)
                result = mg.render_plan(plan, opath,
                                        blur_faces=(face_mode == 'blur'),
                                        carousel_dir=carousel_dir,
                                        carousel_audio=carousel_audio)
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
    --bg: #0a0a14; --panel: #12122a; --accent: #e94560;
    --accent2: #16213e; --text: #e4e4e8; --text2: #8888a0;
    --border: #252545; --success: #2ecc71; --warning: #f39c12;
    --radius: 8px;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    font-size: 13px;
  }

  /* Header */
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 10px 24px; display: flex; align-items: center; gap: 10px;
    position: sticky; top:0; z-index: 10;
  }
  header h1 {
    font-size: 18px; font-weight: 700;
    background: linear-gradient(135deg, var(--accent), #ff6b6b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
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
    background: radial-gradient(ellipse at top, rgba(233,69,96,0.03) 0%, transparent 60%);
  }

  /* Mode tabs */
  .mode-tabs {
    display: flex; gap: 0; margin-bottom: 2px; border-radius: var(--radius);
    overflow: hidden; border: 1px solid var(--border);
  }
  .mode-tab {
    flex: 1; padding: 9px 0; cursor: pointer; font-size: 13px; font-weight: 600;
    text-align: center; transition: all 0.2s; border: none;
    background: rgba(255,255,255,0.03); color: var(--text2);
  }
  .mode-tab.active {
    background: var(--accent); color: #fff;
  }

  /* Cards */
  .card {
    background: rgba(255,255,255,0.02); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px;
  }
  .card h3 {
    font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
    color: var(--text2); margin-bottom: 10px; display: flex; align-items: center; gap: 6px;
  }
  .card h3 .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }

  /* Upload zone */
  .upload-zone {
    border: 2px dashed var(--border); border-radius: var(--radius);
    padding: 28px 20px; text-align: center; cursor: pointer;
    transition: all 0.25s; background: rgba(233,69,96,0.02);
  }
  .upload-zone:hover { border-color: var(--accent); background: rgba(233,69,96,0.06); }
  .upload-zone .icon { font-size: 32px; margin-bottom: 6px; }
  .upload-zone p { color: var(--text2); font-size: 13px; }
  .upload-zone .hl { color: var(--accent); font-weight: 600; }

  /* Video info rows */
  .info-row { display: flex; justify-content: space-between; padding: 4px 0; color: var(--text2); font-size: 12px; }
  .info-row span:last-child { color: var(--text); font-weight: 500; }

  /* Form elements */
  select, input[type=text] {
    padding: 6px 10px; background: rgba(255,255,255,0.04);
    border: 1px solid var(--border); color: var(--text);
    border-radius: 5px; font-size: 12px; width: 100%;
    font-family: inherit;
  }
  select:focus, input[type=text]:focus {
    outline: none; border-color: var(--accent);
  }
  input[type=text] { margin-top: 4px; }

  .setting-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 0;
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
  }

  /* Toggle switch */
  .toggle {
    width: 42px; height: 23px; background: var(--border); border-radius: 12px;
    position: relative; cursor: pointer; transition: 0.25s; flex-shrink: 0;
  }
  .toggle.on { background: var(--accent); }
  .toggle::after {
    content: ''; width: 17px; height: 17px; background: #fff; border-radius: 50%;
    position: absolute; top: 3px; left: 3px; transition: 0.25s;
  }
  .toggle.on::after { left: 22px; }

  /* Buttons */
  .btn {
    padding: 10px 14px; border: 1px solid var(--border); border-radius: 6px;
    background: rgba(255,255,255,0.04); color: var(--text); cursor: pointer;
    font-size: 13px; font-weight: 500; transition: all 0.2s; text-align: center;
    width: 100%; font-family: inherit;
  }
  .btn:hover { background: rgba(233,69,96,0.12); border-color: rgba(233,69,96,0.4); }
  .btn.accent { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn.accent:hover { background: #d63851; filter: brightness(1.1); }
  .btn:disabled { opacity: 0.35; cursor: not-allowed; pointer-events: none; }
  .btn-sm {
    padding: 5px 12px; font-size: 11px; width: auto; border-radius: 4px;
  }

  /* Progress */
  .progress-wrap { padding: 4px 0; }
  .progress-bar {
    width: 100%; height: 5px; background: var(--border); border-radius: 3px; overflow: hidden;
  }
  .progress-bar .fill {
    height: 100%; background: linear-gradient(90deg, var(--accent), #ff6b6b);
    transition: width 0.4s; width: 0%; border-radius: 3px;
  }

  /* Stats grid */
  .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 4px; }
  .stat-card {
    background: rgba(255,255,255,0.03); border: 1px solid var(--border);
    border-radius: 6px; padding: 12px 8px; text-align: center;
  }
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
  .frame-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 10px; }
  .frame-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden;
    transition: transform 0.2s;
  }
  .frame-card:hover { transform: translateY(-2px); }
  .frame-card img { width: 100%; display: block; }
  .frame-card .meta { padding: 8px 10px; font-size: 11px; color: var(--text2); display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 10px; font-weight: 600; }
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
    padding: 7px 0; border-bottom: 1px solid var(--border);
  }
  .download-item .fname { color: var(--text); font-size: 12px; }
  .download-item .fsize { color: var(--text2); font-size: 11px; margin: 0 10px; }

  /* Toast */
  .toast {
    position: fixed; bottom: 20px; right: 20px; background: var(--success); color: #000;
    padding: 12px 20px; border-radius: 8px; font-size: 13px; font-weight: 600;
    z-index: 999; animation: slideUp 0.3s ease;
  }
  @keyframes slideUp { from { transform: translateY(20px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }

  /* Status indicator */
  .status-bar {
    display: flex; align-items: center; gap: 8px; padding: 8px 12px;
    border-radius: 6px; font-size: 12px; margin-top: auto;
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
    width: 20px; height: 20px; border-radius: 50%; background: var(--accent);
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
  document.getElementById('tabMashup').classList.toggle('active', mode==='mashup');
  document.getElementById('panelSingle').style.display = mode==='single' ? 'block' : 'none';
  document.getElementById('panelMashup').style.display = mode==='mashup' ? 'block' : 'none';
  document.getElementById('previewArea').innerHTML = `<div class="empty-state"><div class="icon">${mode==='single'?'🎬':'🎞'}</div><p>${mode==='single'?'上传视频开始处理':'输入素材目录开始混剪'}</p></div>`;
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
    })
  });
  const data = await r.json();
  if(data.ok) startPolling('single');
};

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
      } else if (mode === 'mashup') {
        document.getElementById('btnMashupGenerate').disabled = false;
        showMashupDownloads();
        showToast('混剪完成！');
      }
    } else if (data.status === 'error') {
      setStatus('错误: ' + data.message, 'error');
      document.getElementById('btnProcess').disabled = false;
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
