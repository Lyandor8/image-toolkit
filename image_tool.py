#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
综合图片处理工具 - Image Processing Toolkit
功能：
  1. 图片信息查看（格式、尺寸、颜色分析）
  2. OCR 文字提取（中文+英文）
  3. 图片内容描述（颜色直方图、边缘检测）
  4. 图片格式转换与缩略图生成
  5. 批量处理支持

使用方式：
  python image_tool.py info <图片路径>           # 查看图片信息
  python image_tool.py ocr <图片路径>            # 提取图片文字
  python image_tool.py analyze <图片路径>         # 分析图片内容
  python image_tool.py convert <图片路径> <格式>   # 转换图片格式
  python image_tool.py thumbnail <图片路径>        # 生成缩略图
  python image_tool.py view <图片路径>             # 在浏览器中查看
  python image_tool.py all <图片路径>              # 执行所有分析
"""

import sys
import os
import json
import base64
import io
from pathlib import Path

# ============================================================
# 依赖检查与自动安装
# ============================================================
def ensure_dependencies():
    """检查并安装必要的依赖库"""
    required = {
        "PIL": "Pillow",
        "numpy": "numpy",
    }
    optional = {
        "cv2": "opencv-python",
        "pytesseract": "pytesseract",
        "easyocr": "easyocr",
        "requests": "requests",
    }

    missing_required = []
    missing_optional = []

    import importlib
    for mod_name, pip_name in required.items():
        if importlib.util.find_spec(mod_name) is None:
            missing_required.append(pip_name)

    for mod_name, pip_name in optional.items():
        if importlib.util.find_spec(mod_name) is None:
            missing_optional.append(pip_name)

    if missing_required:
        print(f"[依赖] 正在安装必要依赖: {', '.join(missing_required)}...")
        import subprocess
        for pkg in missing_required:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
            print(f"  ✓ {pkg} 安装完成")

    if missing_optional:
        print(f"[依赖] 可选库未安装: {', '.join(missing_optional)}")
        print(f"[依赖] 部分高级功能将不可用。如需安装，请运行：")
        for pkg in missing_optional:
            print(f"  pip install {pkg}")
        print()

    # 重新加载已安装的模块
    if "PIL" in required or "PIL" in optional:
        import importlib
        importlib.invalidate_caches()


# 在导入前确保依赖
ensure_dependencies()

from PIL import Image, ImageStat, ImageEnhance, ImageFilter, ImageOps
import numpy as np

# 可选导入
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False


# ============================================================
# 1. 图片信息查看
# ============================================================
def get_image_info(image_path):
    """获取图片详细信息"""
    img = Image.open(image_path)

    info = {
        "文件路径": str(Path(image_path).resolve()),
        "文件名": Path(image_path).name,
        "文件大小": f"{os.path.getsize(image_path) / 1024:.2f} KB",
        "格式": img.format,
        "模式": img.mode,
        "尺寸": f"{img.width} x {img.height} 像素",
        "宽高比": f"{img.width / img.height:.2f}",
        "DPI": img.info.get("dpi", "未设置"),
    }

    # 颜色分析
    if img.mode in ("RGB", "RGBA"):
        stat = ImageStat.Stat(img)
        info["平均颜色(RGB)"] = tuple(int(v) for v in stat.mean[:3])
        info["颜色中位数(RGB)"] = tuple(int(v) for v in stat.median[:3])
        info["颜色标准差"] = tuple(int(v) for v in stat.stddev[:3])

        # 判断主色调
        avg_r, avg_g, avg_b = stat.mean[:3]
        if avg_r > avg_g and avg_r > avg_b:
            info["主色调"] = "暖色调（偏红）"
        elif avg_b > avg_r and avg_b > avg_g:
            info["主色调"] = "冷色调（偏蓝）"
        elif avg_g > avg_r and avg_g > avg_b:
            info["主色调"] = "自然色调（偏绿）"
        else:
            info["主色调"] = "中性色调"

        # 亮度分析
        brightness = (avg_r * 0.299 + avg_g * 0.587 + avg_b * 0.114)
        info["亮度"] = f"{brightness:.1f}/255"
        if brightness < 85:
            info["亮度描述"] = "较暗"
        elif brightness < 170:
            info["亮度描述"] = "适中"
        else:
            info["亮度描述"] = "较亮"

    # EXIF 信息（如果有）
    try:
        from PIL.ExifTags import TAGS
        exif_data = img._getexif()
        if exif_data:
            exif_info = {}
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, tag_id)
                if isinstance(value, bytes):
                    value = f"<{len(value)} bytes>"
                exif_info[tag_name] = str(value)
            info["EXIF"] = exif_info
    except Exception:
        info["EXIF"] = "无 EXIF 数据"

    img.close()
    return info


def print_image_info(image_path):
    """格式化打印图片信息"""
    info = get_image_info(image_path)
    print("\n" + "=" * 60)
    print("📷 图片信息")
    print("=" * 60)
    for key, value in info.items():
        if key == "EXIF":
            print(f"\n📋 {key}:")
            if isinstance(value, dict):
                # 只显示关键 EXIF 信息
                important_tags = [
                    "Make", "Model", "DateTimeOriginal", "ExposureTime",
                    "FNumber", "ISOSpeedRatings", "FocalLength",
                    "GPSInfo", "Software", "ImageWidth", "ImageLength"
                ]
                shown = False
                for tag in important_tags:
                    if tag in value:
                        print(f"    {tag}: {value[tag]}")
                        shown = True
                if not shown:
                    for k, v in list(value.items())[:5]:
                        print(f"    {k}: {v}")
                    if len(value) > 5:
                        print(f"    ... 共 {len(value)} 项 EXIF 数据")
            else:
                print(f"    {value}")
        else:
            print(f"  {key}: {value}")
    print("=" * 60 + "\n")
    return info


# ============================================================
# 2. OCR 文字提取
# ============================================================
def ocr_tesseract(image_path):
    """使用 Tesseract 进行 OCR"""
    if not HAS_TESSERACT:
        return None, "Tesseract 未安装。请运行：pip install pytesseract\n还需要安装 Tesseract-OCR 程序：https://github.com/UB-Mannheim/tesseract/wiki"

    img = Image.open(image_path)
    try:
        # 图像预处理：转灰度、增强对比度
        if img.mode != "L":
            img = img.convert("L")
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(2.0)

        # OCR 识别（中英文）
        text = pytesseract.image_to_string(img, lang="chi_sim+eng")
        img.close()
        return text.strip(), None
    except pytesseract.TesseractNotFoundError:
        img.close()
        return None, "未找到 Tesseract-OCR 程序。请从 https://github.com/UB-Mannheim/tesseract/wiki 下载安装"
    except Exception as e:
        img.close()
        return None, f"Tesseract 错误: {e}"


def ocr_easyocr(image_path):
    """使用 EasyOCR 进行 OCR"""
    if not HAS_EASYOCR:
        return None, "EasyOCR 未安装。请运行：pip install easyocr"

    try:
        reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
        result = reader.readtext(image_path)

        if not result:
            return "(未检测到文字)", None

        lines = []
        for bbox, text, confidence in result:
            lines.append(f"[{confidence:.0%}] {text}")

        return "\n".join(lines), None
    except Exception as e:
        return None, f"EasyOCR 错误: {e}"


def extract_text(image_path):
    """从图片中提取文字（自动选择最佳引擎）"""
    print("\n" + "=" * 60)
    print("📝 OCR 文字提取")
    print("=" * 60)

    text = None
    error = None

    # 优先使用 EasyOCR（对中文更好，无需额外安装程序）
    if HAS_EASYOCR:
        print("  使用引擎: EasyOCR")
        text, error = ocr_easyocr(image_path)
    elif HAS_TESSERACT:
        print("  使用引擎: Tesseract")
        text, error = ocr_tesseract(image_path)
    else:
        print("  ⚠ 未安装任何 OCR 引擎")
        print("  请安装 EasyOCR（推荐）:")
        print("    pip install easyocr")
        print("  或安装 Tesseract:")
        print("    pip install pytesseract")
        print("    并下载 Tesseract-OCR: https://github.com/UB-Mannheim/tesseract/wiki")
        return None

    if error:
        print(f"\n  ❌ 错误: {error}")
        return None

    print(f"\n  识别结果:")
    print("  " + "-" * 40)
    if text:
        for line in text.split("\n"):
            print(f"  {line}")
    else:
        print("  (未检测到文字)")
    print("  " + "-" * 40)
    print("=" * 60 + "\n")
    return text


# ============================================================
# 3. 图片内容分析
# ============================================================
def analyze_image(image_path):
    """分析图片内容和特征"""
    print("\n" + "=" * 60)
    print("🔍 图片内容分析")
    print("=" * 60)

    img = Image.open(image_path)
    img_array = np.array(img.convert("RGB"))

    # --- 颜色分析 ---
    print("\n  🎨 颜色分析:")

    # 颜色直方图 - 提取前5种主要颜色
    from collections import Counter
    # 量化颜色（减少颜色数量以便统计）
    quantized = (img_array // 32) * 32 + 16
    pixels = quantized.reshape(-1, 3)
    pixel_tuples = [tuple(p) for p in pixels]
    color_counts = Counter(pixel_tuples)
    top_colors = color_counts.most_common(10)

    print(f"     主要颜色 (前10):")
    for i, (color, count) in enumerate(top_colors[:10], 1):
        percentage = count / len(pixel_tuples) * 100
        hex_color = "#{:02x}{:02x}{:02x}".format(*color)
        print(f"       {i:2}. {hex_color} - 占比 {percentage:.1f}%")

    # 色彩饱和度
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    saturation = np.std([r, g, b], axis=0).mean()
    print(f"\n     色彩饱和度: {saturation:.1f}")
    if saturation < 20:
        print("     → 低饱和度（接近灰度图）")
    elif saturation < 50:
        print("     → 中等饱和度")
    else:
        print("     → 高饱和度（色彩丰富）")

    # --- 纹理分析 ---
    print("\n  🧩 纹理/复杂度分析:")

    if HAS_CV2:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        # 边缘检测
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size * 100
        print(f"     边缘密度: {edge_ratio:.1f}%")
        if edge_ratio < 5:
            print("     → 图像较平滑（大量纯色区域）")
        elif edge_ratio < 15:
            print("     → 中等复杂度")
        else:
            print("     → 高复杂度（大量细节/纹理）")

        # 拉普拉斯方差（清晰度检测）
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        print(f"     清晰度(拉普拉斯方差): {laplacian_var:.1f}")
        if laplacian_var < 100:
            print("     → 图像较模糊")
        elif laplacian_var < 500:
            print("     → 图像清晰度一般")
        else:
            print("     → 图像清晰")
    else:
        print("     (需要 opencv-python 进行纹理分析)")
        print("     安装: pip install opencv-python")

    # --- 区域分割 ---
    print("\n  📐 图像结构:")
    h, w = img_array.shape[:2]

    # 分析上下左右四个区域的平均亮度
    regions = {
        "上部": img_array[:h // 3, :, :],
        "中部": img_array[h // 3:2 * h // 3, :, :],
        "下部": img_array[2 * h // 3:, :, :],
    }
    for region_name, region_pixels in regions.items():
        avg_brightness = region_pixels.mean()
        print(f"     {region_name}平均亮度: {avg_brightness:.1f}/255")

    # 宽高比分析
    aspect_ratio = w / h
    if aspect_ratio > 1.5:
        print(f"     构图: 横向宽图 (宽高比 {aspect_ratio:.2f})")
    elif aspect_ratio < 0.67:
        print(f"     构图: 纵向长图 (宽高比 {aspect_ratio:.2f})")
    else:
        print(f"     构图: 常规比例 (宽高比 {aspect_ratio:.2f})")

    img.close()
    print("\n" + "=" * 60 + "\n")


# ============================================================
# 4. 格式转换
# ============================================================
def convert_image(image_path, target_format):
    """转换图片格式"""
    supported = {"jpg", "jpeg", "png", "gif", "bmp", "webp", "tiff", "ico", "pdf"}
    target_format = target_format.lower().strip(".")

    if target_format not in supported:
        print(f"❌ 不支持的格式: {target_format}")
        print(f"   支持的格式: {', '.join(sorted(supported))}")
        return

    img = Image.open(image_path)
    output_path = str(Path(image_path).with_suffix(f".{target_format}"))

    if img.mode == "RGBA" and target_format in ("jpg", "jpeg"):
        # JPEG 不支持透明通道
        img = img.convert("RGB")

    img.save(output_path, format=target_format.upper() if target_format != "jpg" else "JPEG")
    img.close()

    orig_size = os.path.getsize(image_path)
    new_size = os.path.getsize(output_path)
    print(f"\n✅ 格式转换完成")
    print(f"   原始: {Path(image_path).name} ({orig_size / 1024:.1f} KB)")
    print(f"   输出: {Path(output_path).name} ({new_size / 1024:.1f} KB)")
    print(f"   路径: {output_path}\n")
    return output_path


# ============================================================
# 5. 缩略图生成
# ============================================================
def generate_thumbnail(image_path, size=300):
    """生成缩略图"""
    img = Image.open(image_path)
    img.thumbnail((size, size), Image.LANCZOS)

    stem = Path(image_path).stem
    ext = Path(image_path).suffix
    output_path = str(Path(image_path).parent / f"{stem}_thumb{ext}")

    img.save(output_path)
    print(f"\n✅ 缩略图已生成")
    print(f"   尺寸: {img.width} x {img.height}")
    print(f"   路径: {output_path}\n")
    img.close()
    return output_path


# ============================================================
# 6. 图片浏览器
# ============================================================
def view_in_browser(image_path):
    """在浏览器中查看图片"""
    abs_path = str(Path(image_path).resolve())

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>图片查看器</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        background: #1a1a2e;
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 100vh;
        flex-direction: column;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }}
    .container {{
        max-width: 95vw;
        max-height: 90vh;
        text-align: center;
    }}
    img {{
        max-width: 100%;
        max-height: 80vh;
        border-radius: 8px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.5);
        object-fit: contain;
    }}
    .info {{
        color: #ccc;
        margin-top: 15px;
        font-size: 14px;
    }}
    .filename {{
        color: #e94560;
        margin-top: 20px;
        font-size: 16px;
        word-break: break-all;
    }}
</style>
</head>
<body>
    <div class="container">
        <img src="{abs_path}" alt="图片" id="image">
        <div class="filename">{Path(image_path).name}</div>
        <div class="info" id="info">加载中...</div>
    </div>
    <script>
        const img = document.getElementById('image');
        const info = document.getElementById('info');
        img.onload = function() {{
            info.textContent = `${{this.naturalWidth}} × ${{this.naturalHeight}} 像素`;
        }};
        img.onerror = function() {{
            info.textContent = '⚠ 图片加载失败，请确认文件路径正确';
            info.style.color = '#ff6b6b';
        }};
    </script>
</body>
</html>"""

    html_path = str(Path(image_path).parent / f"_viewer_{Path(image_path).stem}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    import webbrowser
    webbrowser.open(f"file:///{html_path}")
    print(f"\n✅ 已在浏览器中打开图片")
    print(f"   图片: {abs_path}\n")
    return html_path


# ============================================================
# 7. 综合报告
# ============================================================
def generate_report(image_path):
    """生成完整的图片分析报告"""
    print("\n" + "█" * 60)
    print("█" + " " * 58 + "█")
    print("█" + "   📊 综合图片分析报告".center(52) + "█")
    print("█" + " " * 58 + "█")
    print("█" * 60)

    # 1. 基本信息
    info = print_image_info(image_path)

    # 2. 内容分析
    analyze_image(image_path)

    # 3. OCR（如果有文字）
    extract_text(image_path)

    # 4. 生成缩略图
    thumbnail_path = generate_thumbnail(image_path)

    # 5. 输出 JSON 格式报告
    json_path = str(Path(image_path).parent / f"{Path(image_path).stem}_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)
    print(f"📄 JSON 报告已保存: {json_path}\n")

    return info


# ============================================================
# 命令行接口
# ============================================================
def print_usage():
    print("""
╔══════════════════════════════════════════════════════════╗
║          📷 综合图片处理工具 - Image Toolkit             ║
╠══════════════════════════════════════════════════════════╣
║  用法:                                                   ║
║    python image_tool.py <命令> <图片路径> [参数]          ║
║                                                          ║
║  命令:                                                   ║
║    info       查看图片详细信息                            ║
║    ocr        提取图片中的文字                            ║
║    analyze    分析图片内容（颜色、纹理等）                 ║
║    convert    转换图片格式  例: convert img.png jpg        ║
║    thumbnail  生成缩略图                                  ║
║    view       在浏览器中查看图片                          ║
║    all        执行所有分析并生成报告                      ║
║                                                          ║
║  示例:                                                   ║
║    python image_tool.py all screenshot.png                ║
║    python image_tool.py ocr document.jpg                  ║
║    python image_tool.py convert photo.png jpg             ║
║    python image_tool.py view image.jpg                    ║
╚══════════════════════════════════════════════════════════╝
""")


def main():
    if len(sys.argv) < 2:
        print_usage()
        return

    command = sys.argv[1].lower()

    if command in ("-h", "--help", "help"):
        print_usage()
        return

    if len(sys.argv) < 3:
        print("❌ 请指定图片路径")
        print_usage()
        return

    image_path = sys.argv[2]

    if not os.path.exists(image_path):
        print(f"❌ 文件不存在: {image_path}")
        return

    # 检查是否是支持的图片格式
    try:
        img = Image.open(image_path)
        img.close()
    except Exception:
        print(f"❌ 无法打开图片文件: {image_path}")
        print("   请确认文件是有效的图片格式（jpg, png, gif, bmp, webp 等）")
        return

    if command == "info":
        print_image_info(image_path)
    elif command == "ocr":
        extract_text(image_path)
    elif command == "analyze":
        analyze_image(image_path)
    elif command == "convert":
        if len(sys.argv) < 4:
            print("❌ 请指定目标格式，例如: python image_tool.py convert image.png jpg")
            return
        target_format = sys.argv[3]
        convert_image(image_path, target_format)
    elif command == "thumbnail":
        generate_thumbnail(image_path)
    elif command == "view":
        view_in_browser(image_path)
    elif command == "all":
        generate_report(image_path)
    else:
        print(f"❌ 未知命令: {command}")
        print_usage()


if __name__ == "__main__":
    main()