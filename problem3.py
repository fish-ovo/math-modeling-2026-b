# -*- coding: utf-8 -*-
"""
问题3配套代码：双指定图像的相容性判定与艺术加工示意
======================================================================
这份脚本对应问题3的解题思路，核心任务有三部分：

1. 同时指定纸面图案和镜面图案；
2. 在圆柱镜面反射逆映射下，搜索一组几何参数，使两者在同一个反射关系下尽量相容；
3. 判断：
   - 是否能够“精确同时实现”；
   - 若不能，经过艺术加工或简化后，是否具有“较强 / 中等 / 较弱”的相容性。

脚本中默认做两组真实实验：
- 实验1：纸面图案 = 图3，镜面图案 = 图4
- 实验2：纸面图案 = 图4，镜面图案 = 图3

与前面问题3的分析保持一致：
- “精确同时实现”要求非常强，一般不成立；
- 但在艺术加工后，若满足构图嵌入、拓扑结构、局部可读性和顺序结构的相容性，
  则可以得到一个“可解释的、具有意义的”折中设计。

代码特点：
- 更偏脚本化，不做过度工程封装
- 注释尽可能详细，便于直接配合论文写作
- 生成的结果图、过程图、参数表全部保存在当前目录
- 同时所有图片和过程数据也都会显示出来
- 已处理 matplotlib 中文和负号显示问题

依赖：
- numpy
- pandas
- matplotlib
- Pillow

本地运行时请确保当前目录下有：
- 图3.png
- 图4.png

如果是在当前对话环境中运行，也会自动尝试从 /mnt/data 读取。
"""

import os
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image, ImageOps, ImageFilter, ImageDraw


# ============================================================
# 一、matplotlib：解决中文与负号显示问题
# ============================================================

def setup_matplotlib():
    """
    解决两个常见问题：
    1. 中文乱码
    2. 负号显示异常
    """
    candidate_fonts = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "PingFang SC",
        "Arial Unicode MS",
    ]
    available_fonts = {f.name for f in fm.fontManager.ttflist}

    chosen = None
    for name in candidate_fonts:
        if name in available_fonts:
            chosen = name
            break

    if chosen is not None:
        plt.rcParams["font.sans-serif"] = [chosen]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 220
    plt.rcParams["figure.facecolor"] = "#f6f6f6"
    plt.rcParams["axes.facecolor"] = "#fcfcfc"
    plt.rcParams["axes.edgecolor"] = "#bbbbbb"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"


# ============================================================
# 二、文件查找与基础图像处理
# ============================================================

def find_existing_file(candidates):
    """
    在当前目录和 /mnt/data 中寻找文件
    """
    roots = [Path("."), Path("/mnt/data")]
    for root in roots:
        for name in candidates:
            p = root / name
            if p.exists():
                return str(p.resolve())
    return None


def load_rgb_image(path):
    """
    读取 RGB 图像
    """
    return Image.open(path).convert("RGB")


def resize_long_edge(img, target=760):
    """
    为了兼顾运行速度和显示质量，控制长边长度
    """
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= target:
        return img
    scale = target / long_edge
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, Image.LANCZOS)


def auto_crop_subject_by_border(img, threshold=38, pad=10):
    """
    对图4这类主体明显、背景颜色比较统一的图像，做一个主体优先裁切。

    思路：
    1. 读取四周边界像素，估计背景颜色；
    2. 计算每个像素与背景颜色的距离；
    3. 把明显偏离背景的区域视为主体；
    4. 取其包围盒并适当外扩。

    返回：
    - 裁切后的图片
    - 裁切框
    - 裁切面积占原图比例
    """
    arr = np.asarray(img).astype(np.float32)
    h, w, _ = arr.shape

    border = np.concatenate([
        arr[:8].reshape(-1, 3),
        arr[-8:].reshape(-1, 3),
        arr[:, :8, :].reshape(-1, 3),
        arr[:, -8:, :].reshape(-1, 3)
    ], axis=0)

    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    mask = dist > threshold

    ys, xs = np.where(mask)
    if len(xs) < 100 or len(ys) < 100:
        return img, (0, 0, w, h), 1.0

    x1 = max(0, xs.min() - pad)
    x2 = min(w, xs.max() + pad)
    y1 = max(0, ys.min() - pad)
    y2 = min(h, ys.max() + pad)

    crop = img.crop((x1, y1, x2, y2))
    area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)

    return crop, (x1, y1, x2, y2), area_ratio


def np_img(img):
    """
    PIL -> numpy，并归一化到 [0,1]
    """
    return np.asarray(img).astype(np.float32) / 255.0


def to_gray(arr):
    """
    RGB 转灰度
    """
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def light_simplify_for_semantics(img, mode="general"):
    """
    艺术加工 / 简化：
    问题3中并不要求逐像素保持原图，而允许做艺术加工或简化。
    这里做非常轻量的处理：
    - 自动对比度
    - 轻微模糊
    - 再轻微锐化

    目的是保留主体结构，弱化不必要的高频纹理。
    """
    out = ImageOps.autocontrast(img, cutoff=1)

    if mode == "portrait":
        out = out.filter(ImageFilter.GaussianBlur(radius=0.8))
    else:
        out = out.filter(ImageFilter.GaussianBlur(radius=0.6))

    out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=115, threshold=3))
    return out


# ============================================================
# 三、问题3中的结构提取：前景、边缘、拓扑信息
# ============================================================

def box_blur(gray, radius=1.2):
    """
    使用 PIL 的高斯模糊完成轻量平滑
    """
    img = Image.fromarray(np.clip(gray * 255, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(img).astype(np.float32) / 255.0


def otsu_threshold(gray):
    """
    Otsu 阈值法，自动给出灰度阈值
    """
    g = np.clip((gray * 255).astype(np.uint8), 0, 255)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()

    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]

    sigma = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return np.argmax(sigma) / 255.0


def sobel_edges(gray):
    """
    计算 Sobel 边缘强度与二值边缘图
    """
    pad = np.pad(gray, 1, mode="edge")

    gx = (
        pad[0:-2, 2:] + 2 * pad[1:-1, 2:] + pad[2:, 2:]
        - pad[0:-2, 0:-2] - 2 * pad[1:-1, 0:-2] - pad[2:, 0:-2]
    )
    gy = (
        pad[2:, 0:-2] + 2 * pad[2:, 1:-1] + pad[2:, 2:]
        - pad[0:-2, 0:-2] - 2 * pad[0:-2, 1:-1] - pad[0:-2, 2:]
    )

    mag = np.sqrt(gx * gx + gy * gy)
    mag = mag / (mag.max() + 1e-8)

    # 取较强的一部分边缘
    thr = np.quantile(mag, 0.84)
    edge = (mag >= thr).astype(np.uint8)

    return mag, edge


def connected_components(binary):
    """
    8 邻域连通块计数
    """
    binary = (binary > 0).astype(np.uint8)
    h, w = binary.shape
    visited = np.zeros_like(binary, dtype=np.uint8)
    count = 0

    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1),
    ]

    for y in range(h):
        for x in range(w):
            if binary[y, x] and not visited[y, x]:
                count += 1
                stack = [(y, x)]
                visited[y, x] = 1

                while stack:
                    cy, cx = stack.pop()
                    for dy, dx in neighbors:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if binary[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = 1
                                stack.append((ny, nx))
    return count


def count_holes(binary):
    """
    估计孔洞数：
    先对前景取反，把边界连通的背景全部淹没，剩余背景连通块数近似为孔洞数。
    """
    binary = (binary > 0).astype(np.uint8)
    h, w = binary.shape
    inv = 1 - binary
    visited = np.zeros_like(inv, dtype=np.uint8)

    from collections import deque
    q = deque()

    # 从四条边出发，淹没与边界连通的背景
    for x in range(w):
        if inv[0, x] and not visited[0, x]:
            visited[0, x] = 1
            q.append((0, x))
        if inv[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = 1
            q.append((h - 1, x))

    for y in range(h):
        if inv[y, 0] and not visited[y, 0]:
            visited[y, 0] = 1
            q.append((y, 0))
        if inv[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = 1
            q.append((y, w - 1))

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while q:
        cy, cx = q.popleft()
        for dy, dx in neighbors:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w:
                if inv[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = 1
                    q.append((ny, nx))

    holes = 0
    for y in range(h):
        for x in range(w):
            if inv[y, x] and not visited[y, x]:
                holes += 1
                q = deque([(y, x)])
                visited[y, x] = 1
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in neighbors:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if inv[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = 1
                                q.append((ny, nx))

    return holes


def preprocess_structure(arr):
    """
    从图像中提取问题3需要的几类结构信息：
    - gray：灰度图
    - fg：前景二值图
    - edge：边缘二值图
    - edge_strength：边缘强度图
    - components：连通块数
    - holes：孔洞数

    这几项分别对应前面解题思路中的：
    - 构图与灰度分布
    - 主体区域
    - 主轮廓
    - 拓扑结构
    """
    gray = to_gray(arr)
    gray_s = box_blur(gray, radius=1.2)

    thr = otsu_threshold(gray_s)

    # 根据整体亮度决定前景是“偏暗”还是“偏亮”的一侧
    if gray_s.mean() > 0.5:
        fg = (gray_s < thr).astype(np.uint8)
    else:
        fg = (gray_s > thr).astype(np.uint8)

    edge_strength, edge = sobel_edges(gray_s)

    return {
        "gray": gray_s,
        "fg": fg,
        "edge": edge,
        "edge_strength": edge_strength,
        "components": connected_components(fg),
        "holes": count_holes(fg),
    }


# ============================================================
# 四、纸面指定图案在 A4 上的排布
# ============================================================

def place_image_on_a4(img, orientation="portrait", with_frame=True):
    """
    把指定纸面图案排布到 A4 上。
    这里不直接让图片铺满整张纸，而是保留边距，并加轻微边框和阴影，
    这样更容易观察“纸面图案本身是否仍有意义”。

    返回：
    - A4 画布上的纸面指定图案
    - 画布宽高
    """
    if orientation == "portrait":
        a4_w_mm, a4_h_mm = 210.0, 297.0
    else:
        a4_w_mm, a4_h_mm = 297.0, 210.0

    ppm = 6.0
    W = int(round(a4_w_mm * ppm))
    H = int(round(a4_h_mm * ppm))

    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:] = np.array([246, 243, 236], dtype=np.float32) / 255.0

    canvas = Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8)).convert("RGBA")

    work = resize_long_edge(img, 900)
    w, h = work.size

    box_w = int(W * 0.72)
    box_h = int(H * 0.72)
    scale = min(box_w / w, box_h / h)

    resized = work.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))),
        Image.LANCZOS
    )

    if with_frame:
        framed = ImageOps.expand(resized, border=10, fill=(250, 250, 248))
    else:
        framed = resized

    shadow = Image.new("RGBA", (framed.size[0] + 20, framed.size[1] + 20), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)
    draw.rounded_rectangle(
        [10, 10, shadow.size[0] - 2, shadow.size[1] - 2],
        radius=18,
        fill=(0, 0, 0, 55)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))

    cx, cy = W // 2, H // 2

    canvas.alpha_composite(shadow, (cx - shadow.size[0] // 2, cy - shadow.size[1] // 2 + 8))
    canvas.alpha_composite(framed.convert("RGBA"), (cx - framed.size[0] // 2, cy - framed.size[1] // 2))

    out = np.asarray(canvas.convert("RGB")).astype(np.float32) / 255.0
    return out, W, H


# ============================================================
# 五、问题1 / 问题2沿用过来的反射逆映射
# ============================================================

def reflection_inverse_map(theta, z, R, D, h_e):
    """
    圆柱镜面反射逆映射

    圆柱侧面点：
        Q(theta, z) = (R cosθ, R sinθ, z)

    观察者位置：
        E = (D, 0, h_e)

    根据反射定律，求镜面点对应的纸面点。
    这里返回纸面上的二维坐标 (x, y)。
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    Qx = R * cos_t
    Qy = R * sin_t
    Qz = z

    mx = D - Qx
    my = -Qy
    mz = h_e - Qz

    mdotn = mx * cos_t + my * sin_t

    lx = mx - 2.0 * mdotn * cos_t
    ly = my - 2.0 * mdotn * sin_t
    lz = mz

    t = z / np.maximum(h_e - z, 1e-8)

    x = Qx - t * lx
    y = Qy - t * ly

    return x, y


def build_parameter_grid(img_arr, theta_min, theta_max, z_frac_min, z_frac_max, H):
    """
    把镜面图案的像素坐标映射到圆柱镜面参数域
    """
    h, w, _ = img_arr.shape

    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h

    U, V = np.meshgrid(u, v)

    theta = theta_min + (theta_max - theta_min) * U
    z = (z_frac_min + (z_frac_max - z_frac_min) * (1 - V)) * H

    return theta, z


def bilinear_splat(canvas_sum, canvas_wgt, x, y, colors):
    """
    把镜面图案逆映射后双线性散点投到纸面
    """
    Hc, Wc, _ = canvas_sum.shape

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)

    dx = x - x0
    dy = y - y0

    valid = (x0 >= 0) & (x0 < Wc - 1) & (y0 >= 0) & (y0 < Hc - 1)

    x0 = x0[valid]
    y0 = y0[valid]
    dx = dx[valid]
    dy = dy[valid]
    c = colors[valid]

    w00 = (1 - dx) * (1 - dy)
    w10 = dx * (1 - dy)
    w01 = (1 - dx) * dy
    w11 = dx * dy

    for ox, oy, ww in [(0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)]:
        np.add.at(canvas_wgt, (y0 + oy, x0 + ox), ww)
        for ch in range(3):
            np.add.at(canvas_sum[:, :, ch], (y0 + oy, x0 + ox), c[:, ch] * ww)


def bilinear_sample(img_arr, x, y):
    """
    从纸面中双线性采样，重建镜面预览图
    """
    H, W, C = img_arr.shape

    x = np.clip(x, 0, W - 2)
    y = np.clip(y, 0, H - 2)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)

    dx = x - x0
    dy = y - y0

    v00 = img_arr[y0, x0]
    v10 = img_arr[y0, x0 + 1]
    v01 = img_arr[y0 + 1, x0]
    v11 = img_arr[y0 + 1, x0 + 1]

    out = (
        v00 * ((1 - dx) * (1 - dy))[:, None]
        + v10 * (dx * (1 - dy))[:, None]
        + v01 * ((1 - dx) * dy)[:, None]
        + v11 * (dx * dy)[:, None]
    )
    return out


# ============================================================
# 六、把指定镜面图案逆映射到纸面：形成“反射有效区”
# ============================================================

def inverse_project_mirror(mirror_arr, canvas_w, canvas_h, theta_half_deg, z1, z2, target_ratio=0.34):
    """
    给定镜面图案，搜索一个有限镜面窗口，把它逆映射到纸面中。

    这里与问题3的思路一致：
    - 并不是要求整张纸都去满足镜面图案；
    - 而是让镜面图案只占据纸面中的反射有效区 A_G；
    - 然后考察该区域与指定纸面图案之间是否相容。
    """
    h, w, _ = mirror_arr.shape
    aspect = h / w

    # 仍沿用前面问题1中的圆柱高径比思路
    R = 1.0
    H = 2.0 * aspect * R

    D = 6.0 * R
    h_e = 1.45 * H

    theta_min = -math.radians(theta_half_deg)
    theta_max = math.radians(theta_half_deg)

    theta, z = build_parameter_grid(mirror_arr, theta_min, theta_max, z1, z2, H)
    x_raw, y_raw = reflection_inverse_map(theta, z, R, D, h_e)

    x_min, x_max = x_raw.min(), x_raw.max()
    y_min, y_max = y_raw.min(), y_raw.max()

    raw_w = x_max - x_min
    raw_h = y_max - y_min

    # 让有效区既不要太小，也不要吞掉整张纸
    page_area = canvas_w * canvas_h
    ideal_scale = math.sqrt((target_ratio * page_area) / max(raw_w * raw_h, 1e-8))

    scale_bound = min(canvas_w * 0.82 / raw_w, canvas_h * 0.82 / raw_h)
    scale = min(ideal_scale, scale_bound)

    x_mid = (x_min + x_max) / 2
    y_mid = (y_min + y_max) / 2

    cx, cy = canvas_w / 2, canvas_h / 2

    xp = (x_raw - x_mid) * scale + cx
    yp = cy - (y_raw - y_mid) * scale

    canvas_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas_wgt = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    bilinear_splat(canvas_sum, canvas_wgt, xp.ravel(), yp.ravel(), mirror_arr.reshape(-1, 3))

    valid = canvas_wgt > 1e-8
    active_layer = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    active_layer[valid] = canvas_sum[valid] / canvas_wgt[valid, None]

    info = {
        "R": R,
        "H": H,
        "D": D,
        "h_e": h_e,
        "H_over_R": H / R,
        "D_over_R": D / R,
        "h_e_over_H": h_e / H,
        "xp": xp,
        "yp": yp,
        "theta_half_deg": theta_half_deg,
        "z1": z1,
        "z2": z2,
        "active_ratio": valid.mean(),
    }

    return active_layer, valid.astype(np.float32), info


# ============================================================
# 七、问题3核心：双指定图案的相容性评价
# ============================================================

def mask_bbox(mask):
    """
    求掩膜的包围盒
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, mask.shape[1], mask.shape[0])
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def crop_to_bbox(arr, bbox):
    """
    按包围盒裁切
    """
    x1, y1, x2, y2 = bbox
    return arr[y1:y2, x1:x2]


def compare_active_with_paper(active_layer, active_mask, paper_canvas):
    """
    比较“镜面逆映射得到的有效区图层”与“指定纸面图案”在相同区域上的相容程度。

    对应前面问题3的四类条件：
    1. 构图 / 灰度分布相容
    2. 主轮廓相容（边缘 IoU）
    3. 拓扑结构相容（连通块 + 孔洞）
    4. 顺序结构相容（径向 / 角向分布）

    返回：
    - 灰度相关性
    - 边缘 IoU
    - 拓扑相容分数
    - 顺序相容分数
    - 精确实现误差
    - 综合相容分数
    """
    bbox = mask_bbox(active_mask)

    a_crop = crop_to_bbox(active_layer, bbox)
    p_crop = crop_to_bbox(paper_canvas, bbox)
    m_crop = crop_to_bbox(active_mask, bbox)

    a_pre = preprocess_structure(a_crop)
    p_pre = preprocess_structure(p_crop)

    # --------------------------------------------------------
    # 1) 灰度相关性：衡量整体明暗与主构图是否匹配
    # --------------------------------------------------------
    mask = m_crop > 0
    ag = a_pre["gray"][mask]
    pg = p_pre["gray"][mask]

    if ag.size < 10:
        gray_corr = 0.0
        exact_mse = 1.0
    else:
        agn = ag - ag.mean()
        pgn = pg - pg.mean()
        denom = np.sqrt((agn ** 2).sum() * (pgn ** 2).sum()) + 1e-8
        gray_corr = float((agn * pgn).sum() / denom)
        gray_corr = (gray_corr + 1) / 2
        exact_mse = float(np.mean((ag - pg) ** 2))

    # --------------------------------------------------------
    # 2) 边缘 IoU：衡量主轮廓重合程度
    # --------------------------------------------------------
    edge_a = (a_pre["edge"] & mask).astype(np.uint8)
    edge_p = (p_pre["edge"] & mask).astype(np.uint8)

    inter = (edge_a & edge_p).sum()
    union = ((edge_a | edge_p) > 0).sum()
    edge_iou = float(inter / (union + 1e-8))

    # --------------------------------------------------------
    # 3) 拓扑相容：连通块数、孔洞数的差异
    # --------------------------------------------------------
    comp_a = a_pre["components"]
    comp_p = p_pre["components"]
    hole_a = a_pre["holes"]
    hole_p = p_pre["holes"]

    comp_score = 1.0 - abs(comp_a - comp_p) / max(comp_a, comp_p, 1)
    hole_score = 1.0 - abs(hole_a - hole_p) / max(hole_a, hole_p, 1)
    topo_score = 0.6 * comp_score + 0.4 * hole_score

    # --------------------------------------------------------
    # 4) 顺序相容：比较径向、角向上的主体分布
    #    这对应前面分析中的“内外层次”和“环向展开顺序”
    # --------------------------------------------------------
    yy, xx = np.indices(mask.shape)
    cy, cx = mask.shape[0] / 2, mask.shape[1] / 2

    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ang = np.arctan2(yy - cy, xx - cx)

    fg_a = (a_pre["fg"] & mask).astype(np.uint8)
    fg_p = (p_pre["fg"] & mask).astype(np.uint8)

    def profile_corr(coord, fg1, fg2, bins):
        ids = np.digitize(coord.ravel(), bins) - 1
        f1 = fg1.ravel()
        f2 = fg2.ravel()

        prof1 = []
        prof2 = []

        for k in range(len(bins) - 1):
            sel = (ids == k)
            if sel.sum() == 0:
                prof1.append(0.0)
                prof2.append(0.0)
            else:
                prof1.append(float(f1[sel].mean()))
                prof2.append(float(f2[sel].mean()))

        p1 = np.array(prof1)
        p2 = np.array(prof2)

        p1n = p1 - p1.mean()
        p2n = p2 - p2.mean()

        denom = np.sqrt((p1n ** 2).sum() * (p2n ** 2).sum()) + 1e-8
        return float((p1n * p2n).sum() / denom)

    radial_bins = np.linspace(rr.min(), rr.max() + 1e-6, 16)
    angular_bins = np.linspace(-math.pi, math.pi, 19)

    radial_corr = (profile_corr(rr, fg_a, fg_p, radial_bins) + 1) / 2
    angular_corr = (profile_corr(ang, fg_a, fg_p, angular_bins) + 1) / 2

    order_score = 0.5 * radial_corr + 0.5 * angular_corr

    # --------------------------------------------------------
    # 精确同时实现的像素级误差
    # --------------------------------------------------------
    exact_psnr = 10.0 * math.log10(1.0 / max(exact_mse, 1e-12))

    # --------------------------------------------------------
    # 综合相容分数
    # 说明：
    # - 灰度相关性与边缘 IoU 更直接体现“图像是否像同一类结构”
    # - 拓扑和顺序是问题3中的结构性条件
    # --------------------------------------------------------
    total_score = (
        0.35 * gray_corr +
        0.25 * edge_iou +
        0.20 * topo_score +
        0.20 * order_score
    )

    return {
        "gray_corr": gray_corr,
        "edge_iou": edge_iou,
        "topo_score": topo_score,
        "order_score": order_score,
        "components_active": comp_a,
        "components_paper": comp_p,
        "holes_active": hole_a,
        "holes_paper": hole_p,
        "exact_mse": exact_mse,
        "exact_psnr": exact_psnr,
        "compatibility_score": total_score,
        "bbox": bbox,
        "active_pre": a_pre,
        "paper_pre": p_pre,
    }


# ============================================================
# 八、搜索一组“最相容”的反射几何参数
# ============================================================

def search_best_geometry(paper_canvas, mirror_arr, target_ratio=0.34):
    """
    在一组合理的反射窗口参数中做遍历搜索：
    - 镜面半角
    - 高度区间下界
    - 高度区间上界

    目的不是“寻找绝对最优的工程参数”，而是：
    在前面问题3的理论框架下，找出对于当前双指定图案，
    哪一组反射几何会让它们最接近“相容”。

    返回：
    - 全部搜索记录表
    - 最佳参数对应的详细结果
    """
    rows = []
    best = None

    for theta_half_deg in [38, 45, 52, 58, 64, 70]:
        for z1 in [0.14, 0.18, 0.22, 0.26]:
            for z2 in [0.76, 0.82, 0.88, 0.92]:
                if z2 <= z1:
                    continue

                active_layer, active_mask, geo = inverse_project_mirror(
                    mirror_arr,
                    canvas_w=paper_canvas.shape[1],
                    canvas_h=paper_canvas.shape[0],
                    theta_half_deg=theta_half_deg,
                    z1=z1,
                    z2=z2,
                    target_ratio=target_ratio,
                )

                cmp = compare_active_with_paper(active_layer, active_mask, paper_canvas)

                row = {
                    "theta_half_deg": theta_half_deg,
                    "z1": z1,
                    "z2": z2,
                    "active_ratio": geo["active_ratio"],
                    "H_over_R": geo["H_over_R"],
                    "gray_corr": cmp["gray_corr"],
                    "edge_iou": cmp["edge_iou"],
                    "topo_score": cmp["topo_score"],
                    "order_score": cmp["order_score"],
                    "exact_mse": cmp["exact_mse"],
                    "exact_psnr": cmp["exact_psnr"],
                    "compatibility_score": cmp["compatibility_score"],
                    "components_active": cmp["components_active"],
                    "components_paper": cmp["components_paper"],
                    "holes_active": cmp["holes_active"],
                    "holes_paper": cmp["holes_paper"],
                }
                rows.append(row)

                if (best is None) or (cmp["compatibility_score"] > best[0]):
                    best = (
                        cmp["compatibility_score"],
                        theta_half_deg,
                        z1,
                        z2,
                        active_layer,
                        active_mask,
                        geo,
                        cmp,
                    )

    df = pd.DataFrame(rows).sort_values("compatibility_score", ascending=False).reset_index(drop=True)
    return df, best


# ============================================================
# 九、艺术加工后的纸面示意图
# ============================================================

def smooth_blend(base_canvas, active_layer, active_mask, blur_radius=18, strength=0.52):
    """
    用平滑过渡带把纸面指定图与镜面逆映射图层融合，
    这一步对应问题3中的“艺术加工”。

    注意：
    - 这不是在说任意两图都能精确共存；
    - 而是在“最相容参数”下，给出一个折中的示意图；
    - 用来可视化“当允许艺术加工时，双图案能否较好共存”。

    参数 strength 表示有效区图层的注入强度。
    """
    mask_img = Image.fromarray(np.clip(active_mask * 255, 0, 255).astype(np.uint8))
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    alpha = np.asarray(mask_img).astype(np.float32) / 255.0
    alpha = (alpha * strength)[:, :, None]

    active_filled = active_layer.copy()
    active_filled[active_mask < 1e-8] = base_canvas[active_mask < 1e-8]

    out = np.clip(base_canvas * (1 - alpha) + active_filled * alpha, 0, 1)
    return out, alpha[:, :, 0]


def reconstruct_from_paper(final_paper, xp, yp, target_shape):
    """
    从最终纸面设计图中再采样，得到镜面重建预览图
    """
    h, w = target_shape[:2]
    sampled = bilinear_sample(final_paper, xp.ravel(), yp.ravel())
    recon = sampled.reshape(h, w, 3)
    return recon


def grade_compatibility(score):
    """
    根据综合相容分数给出艺术加工后的相容等级。

    说明：
    这不是数学真理，而是一个清晰的判定规则：
    - 分数很高：说明双图案经过简化后结构上较匹配
    - 中间分数：说明可做，但需要较强的艺术加工
    - 分数较低：说明二者在当前题意下相容性弱
    """
    if score >= 0.72:
        return "较强"
    elif score >= 0.58:
        return "中等"
    else:
        return "较弱"


# ============================================================
# 十、单组双指定图案的完整实验流程
# ============================================================

def run_pair(pair_name, paper_img, mirror_img, orientation="portrait"):
    """
    完整跑一组“指定纸面图案 + 指定镜面图案”的实验：

    1. 把纸面图案排布到 A4 上；
    2. 对镜面图案做适度简化；
    3. 搜索最相容的反射几何；
    4. 判断是否能够精确同时实现；
    5. 若不能，给出艺术加工后的折中示意图；
    6. 保存并显示所有过程图、结果图、数据表。
    """
    # --------------------------------------------------------
    # 1) 纸面指定图案排布到 A4
    # --------------------------------------------------------
    paper_canvas, W, H = place_image_on_a4(paper_img, orientation=orientation, with_frame=True)

    # --------------------------------------------------------
    # 2) 镜面指定图案做适度简化
    # --------------------------------------------------------
    mirror_img = resize_long_edge(mirror_img, 760)
    mode = "portrait" if mirror_img.size[1] >= mirror_img.size[0] else "general"
    mirror_img = light_simplify_for_semantics(mirror_img, mode=mode)
    mirror_arr = np_img(mirror_img)

    # --------------------------------------------------------
    # 3) 搜索最相容参数
    # --------------------------------------------------------
    target_ratio = 0.34 if orientation == "portrait" else 0.36
    search_df, best = search_best_geometry(paper_canvas, mirror_arr, target_ratio=target_ratio)

    _, theta_half_deg, z1, z2, active_layer, active_mask, geo, cmp = best

    # --------------------------------------------------------
    # 4) 艺术加工后的折中纸面示意
    # --------------------------------------------------------
    blended, alpha = smooth_blend(
        paper_canvas,
        active_layer,
        active_mask,
        blur_radius=18,
        strength=0.52
    )

    # --------------------------------------------------------
    # 5) 从融合后的纸面图重建镜面预览
    # --------------------------------------------------------
    recon = reconstruct_from_paper(blended, geo["xp"], geo["yp"], mirror_arr.shape)
    diff = np.mean(np.abs(recon - mirror_arr), axis=2)

    recon_mse = float(np.mean((recon - mirror_arr) ** 2))
    recon_psnr = 10.0 * math.log10(1.0 / max(recon_mse, 1e-12))

    # --------------------------------------------------------
    # 6) 判定：精确同时实现是否成立
    # --------------------------------------------------------
    exact_possible = bool(
        (cmp["exact_mse"] < 0.002) and
        (cmp["gray_corr"] > 0.95) and
        (cmp["edge_iou"] > 0.50)
    )

    artistic_grade = grade_compatibility(cmp["compatibility_score"])

    summary = pd.DataFrame([{
        "图像对": pair_name,
        "A4方向": "竖放" if orientation == "portrait" else "横放",
        "镜面半角(度)": theta_half_deg,
        "高度区间下界": z1,
        "高度区间上界": z2,
        "有效区面积占比": round(float(geo["active_ratio"]), 4),
        "建议圆柱高径比 H/R": round(float(geo["H_over_R"]), 4),
        "灰度相关性": round(float(cmp["gray_corr"]), 4),
        "边缘IoU": round(float(cmp["edge_iou"]), 4),
        "拓扑相容分数": round(float(cmp["topo_score"]), 4),
        "顺序相容分数": round(float(cmp["order_score"]), 4),
        "综合相容分数": round(float(cmp["compatibility_score"]), 4),
        "精确同时实现是否成立": "是" if exact_possible else "否",
        "艺术加工后的相容等级": artistic_grade,
        "融合后镜面重建MSE": round(recon_mse, 6),
        "融合后镜面重建PSNR": round(recon_psnr, 4),
        "有效区连通块数": int(cmp["components_active"]),
        "纸面对应区连通块数": int(cmp["components_paper"]),
        "有效区孔洞数": int(cmp["holes_active"]),
        "纸面对应区孔洞数": int(cmp["holes_paper"]),
    }])

    # --------------------------------------------------------
    # 7) 保存文件
    # --------------------------------------------------------
    prefix = pair_name.replace(" ", "_")

    Image.fromarray(np.clip(paper_canvas * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_纸面指定图在A4中的排布.png"
    )
    Image.fromarray(np.clip(mirror_arr * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_镜面指定图_简化后.png"
    )
    Image.fromarray(np.clip(active_layer * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_镜面逆映射到纸面的有效区图层.png"
    )
    Image.fromarray(np.clip(active_mask * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_有效区掩膜.png"
    )
    Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_融合权重图.png"
    )
    Image.fromarray(np.clip(blended * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_艺术加工后的纸面示意图.png"
    )
    Image.fromarray(np.clip(recon * 255, 0, 255).astype(np.uint8)).save(
        f"{prefix}_融合后镜面重建图.png"
    )
    plt.imsave(f"{prefix}_融合后镜面误差热图.png", diff, cmap="magma")

    search_df.to_csv(f"{prefix}_参数搜索结果.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(f"{prefix}_结果汇总.csv", index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # 8) 图像显示
    # --------------------------------------------------------
    fig = plt.figure(figsize=(18, 11), facecolor="#f5f5f5")
    gs = fig.add_gridspec(2, 4, hspace=0.22, wspace=0.08)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow((paper_canvas * 255).astype(np.uint8))
    ax1.set_title(f"{pair_name}\n纸面指定图")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow((mirror_arr * 255).astype(np.uint8))
    ax2.set_title(f"{pair_name}\n镜面指定图")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(active_mask, cmap="magma")
    ax3.set_title("反射有效区掩膜")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow((active_layer * 255).astype(np.uint8))
    ax4.set_title("镜面逆映射到纸面")
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow((blended * 255).astype(np.uint8))
    ax5.set_title("艺术加工后的纸面示意图")
    ax5.axis("off")

    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow((recon * 255).astype(np.uint8))
    ax6.set_title("融合后镜面重建图")
    ax6.axis("off")

    ax7 = fig.add_subplot(gs[1, 2])
    ax7.imshow(diff, cmap="magma")
    ax7.set_title("镜面误差热图")
    ax7.axis("off")

    ax8 = fig.add_subplot(gs[1, 3])
    top10 = search_df.head(10)
    ax8.plot(top10.index + 1, top10["compatibility_score"], marker="o", linewidth=1.8)
    ax8.set_title("前10组参数的综合相容分数")
    ax8.set_xlabel("排序")
    ax8.set_ylabel("分数")
    ax8.grid(alpha=0.25)

    plt.show()

    # 单独显示关键相容指标柱状图
    plt.figure(figsize=(8.2, 4.8))
    metrics = ["灰度相关性", "边缘IoU", "拓扑相容分数", "顺序相容分数", "综合相容分数"]
    vals = [float(summary.loc[0, m]) for m in metrics]
    plt.bar(metrics, vals)
    plt.ylim(0, 1)
    plt.title(f"{pair_name}：关键相容指标")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # 9) 数据表显示
    # --------------------------------------------------------
    print("\n" + "=" * 88)
    print(f"{pair_name} 结果汇总")
    print("=" * 88)
    print(summary.to_string(index=False))

    print("\n" + "=" * 88)
    print(f"{pair_name} 参数搜索结果（前15行）")
    print("=" * 88)
    print(search_df.head(15).to_string(index=False))

    return summary, search_df


# ============================================================
# 十一、主程序
# ============================================================

def main():
    setup_matplotlib()

    print("当前工作目录：", os.getcwd())

    fig3_path = find_existing_file(["图3.png", "fig3.png", "Figure3.png"])
    fig4_path = find_existing_file(["图4.png", "fig4.png", "Figure4.png"])

    if fig3_path is None or fig4_path is None:
        raise FileNotFoundError(
            "未找到 图3.png 或 图4.png。\n"
            "请把这两个文件放在当前目录，或确认它们位于 /mnt/data。"
        )

    print("找到文件：")
    print("图3 ->", fig3_path)
    print("图4 ->", fig4_path)

    fig3 = load_rgb_image(fig3_path)
    fig4 = load_rgb_image(fig4_path)

    # 图4做主体优先裁切，更符合前面问题3中“保留主要意义结构”的处理方式
    fig4_crop, crop_box, crop_ratio = auto_crop_subject_by_border(fig4)
    print("\n图4自动裁切框：", crop_box)
    print("图4裁切面积占原图比例：", round(crop_ratio, 4))

    # --------------------------------------------------------
    # 实验1：纸面图3，镜面图4
    # --------------------------------------------------------
    summary1, search1 = run_pair(
        pair_name="纸面图3_镜面图4",
        paper_img=fig3,
        mirror_img=fig4_crop,
        orientation="portrait"
    )

    # --------------------------------------------------------
    # 实验2：纸面图4，镜面图3
    # --------------------------------------------------------
    summary2, search2 = run_pair(
        pair_name="纸面图4_镜面图3",
        paper_img=fig4_crop,
        mirror_img=fig3,
        orientation="landscape"
    )

    # --------------------------------------------------------
    # 总体汇总
    # --------------------------------------------------------
    all_summary = pd.concat([summary1, summary2], ignore_index=True)
    all_summary.to_csv("问题3_总体结果汇总.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 88)
    print("问题3总体结果汇总")
    print("=" * 88)
    print(all_summary.to_string(index=False))

    # 两组图像对相容性对比图
    plt.figure(figsize=(9, 5))
    x = np.arange(2)

    score = all_summary["综合相容分数"].astype(float).values
    edge_iou = all_summary["边缘IoU"].astype(float).values
    topo = all_summary["拓扑相容分数"].astype(float).values

    plt.plot(x, score, marker="o", linewidth=2, label="综合相容分数")
    plt.plot(x, edge_iou, marker="s", linewidth=2, label="边缘IoU")
    plt.plot(x, topo, marker="^", linewidth=2, label="拓扑相容分数")

    plt.xticks(x, all_summary["图像对"])
    plt.ylim(0, 1)
    plt.title("问题3两组双指定图像对的相容性对比")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig("问题3_两组图像对相容性对比图.png", dpi=220)
    plt.show()

    print("\n所有结果文件已保存到当前目录。")


if __name__ == "__main__":
    main()