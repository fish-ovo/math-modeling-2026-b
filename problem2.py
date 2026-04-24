# -*- coding: utf-8 -*-
"""
第2问配套代码：纸面图案与镜面图案均有意义的构造性验证
======================================================================
这份脚本完成两类实验：

【情形A：镜面图案不预先指定】
- 我们主动选择一个镜面图案（这里用“图4猫”作为镜面目标）
- 同时在纸面自由区放置另一幅有意义图案（这里用“图3蒙娜丽莎”作为纸面主图）
- 最终生成：纸面看起来有意义，镜面中也能看到有意义的图案

【情形B：镜面图案已指定】
- 镜面图案固定（这里用“图3蒙娜丽莎”作为指定镜面目标）
- 纸面仍然设计为一幅有意义作品（这里用“图4猫”作为纸面主图）
- 最终生成：镜面目标被保留，同时纸面整体仍具有明确意义

代码特点：
1. 脚本化，不做复杂工程封装
2. 注释尽可能详细，便于直接写进论文“求解与实现”部分
3. 自动保存过程图、结果图、参数表到当前目录
4. 保存之外，也会把过程数据和图片显示出来
5. 解决中文和负号显示问题
6. 依赖包尽量少：numpy、pandas、matplotlib、Pillow

当前环境下默认读取：
- 图3.png
- 图4.png
若本地运行，请把这两个文件放在当前目录。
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
# 一、matplotlib 中文与负号显示设置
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
    plt.rcParams["figure.facecolor"] = "#f7f7f7"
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


def resize_long_edge(img, target_long_edge=800):
    """
    为了兼顾运行速度和显示效果，统一控制输入图像尺度
    """
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= target_long_edge:
        return img
    scale = target_long_edge / long_edge
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return img.resize(new_size, Image.LANCZOS)


def auto_crop_subject_by_border(img, threshold=38, pad=10):
    """
    用于像“图4猫”这种背景较统一、主体居中的图像
    思路：
    - 取四周边界像素估计背景颜色
    - 颜色距离大于阈值的区域看作前景
    - 得到前景包围盒并适当外扩
    """
    arr = np.asarray(img).astype(np.float32)
    h, w, _ = arr.shape

    border_pixels = np.concatenate([
        arr[:8, :, :].reshape(-1, 3),
        arr[-8:, :, :].reshape(-1, 3),
        arr[:, :8, :].reshape(-1, 3),
        arr[:, -8:, :].reshape(-1, 3)
    ], axis=0)

    bg = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    mask = dist > threshold

    ys, xs = np.where(mask)
    if len(xs) < 100 or len(ys) < 100:
        return img, (0, 0, w, h), 1.0

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    cropped = img.crop((x1, y1, x2, y2))
    area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)
    return cropped, (x1, y1, x2, y2), area_ratio


def simplify_for_mirror_target(img, mode="general"):
    """
    第2问中，镜面图案若过于依赖高频细节，逆映射到纸面后不利于整体可读性。
    因此做一个非常轻量的简化处理：
    - 自动对比度
    - 轻微模糊
    - 再做轻微锐化
    """
    out = ImageOps.autocontrast(img, cutoff=1)

    if mode == "portrait":
        out = out.filter(ImageFilter.GaussianBlur(radius=0.9))
    else:
        out = out.filter(ImageFilter.GaussianBlur(radius=0.6))

    out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=120, threshold=3))
    return out


def np_img(img):
    """
    PIL -> numpy，归一化到 [0,1]
    """
    return np.asarray(img).astype(np.float32) / 255.0


# ============================================================
# 三、反射逆映射：与问题1保持一致
# ============================================================

def reflection_inverse_map(theta, z, R, D, h_e):
    """
    圆柱镜面反射逆映射（纸面位于 z=0）：

    圆柱侧面点：
        Q(theta, z) = (R cosθ, R sinθ, z)

    观察者位置：
        E = (D, 0, h_e)

    根据反射定律可求得镜面点对应的纸面点。
    这里返回的是纸面平面上的二维坐标 (x, y)。

    参数：
        theta: 镜面点的圆周角
        z    : 镜面点高度
        R    : 圆柱半径（归一化尺度）
        D    : 观察距离
        h_e  : 观察高度
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # 镜面点 Q
    Qx = R * cos_t
    Qy = R * sin_t
    Qz = z

    # 法向量 n
    nx = cos_t
    ny = sin_t
    nz = 0.0

    # m = E - Q
    mx = D - Qx
    my = -Qy
    mz = h_e - Qz

    mdotn = mx * nx + my * ny + mz * nz

    # 反射方向
    lx = mx - 2.0 * mdotn * nx
    ly = my - 2.0 * mdotn * ny
    lz = mz

    denom = np.maximum(h_e - z, 1e-8)
    t = z / denom

    x = Qx - t * lx
    y = Qy - t * ly
    return x, y


def build_parameter_grid(img_arr, theta_min, theta_max, z_frac_min, z_frac_max, H):
    """
    把镜面目标图像的像素网格映射到镜面参数域：
        u -> theta
        v -> z

    镜面窗口只取圆柱前方一段角域和一段高度区间，
    这是第2问中“主动压缩反射有效区、保留自由设计区”的关键。
    """
    h, w, _ = img_arr.shape

    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h

    U, V = np.meshgrid(u, v)

    theta = theta_min + (theta_max - theta_min) * U
    z = (z_frac_min + (z_frac_max - z_frac_min) * (1.0 - V)) * H

    return theta, z


# ============================================================
# 四、投影到纸面：生成“反射有效区图层”
# ============================================================

def bilinear_splat(canvas_sum, canvas_wgt, x, y, colors):
    """
    把目标图像颜色双线性散点投影到纸面画布上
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
    从纸面图案中再采样，重建镜面预览图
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


def project_mirror_target_to_paper(
    mirror_img_arr,
    canvas_w,
    canvas_h,
    orientation,
    theta_half_deg,
    z_frac_min,
    z_frac_max,
    target_active_ratio=0.34,
):
    """
    把镜面目标图像映射到纸面，得到：
    - active_layer：反射有效区图层
    - active_mask ：有效区掩膜
    - geometry_info：几何参数信息

    这里采用一个与第1问一致的思想：
    1. 用镜面目标图像的高宽比决定圆柱高径比 H/R
    2. 控制镜面窗口大小，使有效区只占纸张的一部分，给第2问的“自由设计区”留空间
    """
    h, w, _ = mirror_img_arr.shape
    aspect = h / w

    # 按第1问思路：H/(2R) ≈ h/w，因此 H/R ≈ 2(h/w)
    R = 1.0
    H = 2.0 * aspect * R

    # 观察几何：不取极端，只取稳定配置
    D = 6.0 * R
    h_e = 1.45 * H

    theta_min = -math.radians(theta_half_deg)
    theta_max = math.radians(theta_half_deg)

    theta_grid, z_grid = build_parameter_grid(
        mirror_img_arr,
        theta_min=theta_min,
        theta_max=theta_max,
        z_frac_min=z_frac_min,
        z_frac_max=z_frac_max,
        H=H,
    )

    x_raw, y_raw = reflection_inverse_map(theta_grid, z_grid, R=R, D=D, h_e=h_e)

    # 把几何坐标缩放到 A4 纸面画布
    x_min, x_max = x_raw.min(), x_raw.max()
    y_min, y_max = y_raw.min(), y_raw.max()

    raw_w = x_max - x_min
    raw_h = y_max - y_min

    # 第2问希望保留足够自由区，因此不让有效区铺满整张纸
    # 这里用目标活跃面积比例进行尺度控制
    page_area = canvas_w * canvas_h
    region_area_raw = raw_w * raw_h
    ideal_scale = math.sqrt((target_active_ratio * page_area) / max(region_area_raw, 1e-8))

    # 再加上边距约束
    margin = 0.10
    scale_bound = min(
        canvas_w * (1 - 2 * margin) / raw_w,
        canvas_h * (1 - 2 * margin) / raw_h
    )

    scale = min(ideal_scale, scale_bound)

    x_mid = (x_min + x_max) / 2.0
    y_mid = (y_min + y_max) / 2.0

    center_px = np.array([canvas_w / 2.0, canvas_h / 2.0], dtype=np.float32)

    xp = (x_raw - x_mid) * scale + center_px[0]
    yp = center_px[1] - (y_raw - y_mid) * scale

    # 纸面图层初始化
    canvas_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas_wgt = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    colors = mirror_img_arr.reshape(-1, 3)
    bilinear_splat(canvas_sum, canvas_wgt, xp.ravel(), yp.ravel(), colors)

    valid_mask = canvas_wgt > 1e-8
    active_layer = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    active_layer[valid_mask] = canvas_sum[valid_mask] / canvas_wgt[valid_mask, None]

    geometry_info = {
        "mirror_w": w,
        "mirror_h": h,
        "aspect_h_w": aspect,
        "R": R,
        "H": H,
        "H_over_R": H / R,
        "D": D,
        "h_e": h_e,
        "D_over_R": D / R,
        "h_e_over_H": h_e / H,
        "theta_half_deg": theta_half_deg,
        "z_frac_min": z_frac_min,
        "z_frac_max": z_frac_max,
        "active_ratio": valid_mask.mean(),
        "xp": xp,
        "yp": yp,
    }

    return active_layer, valid_mask.astype(np.float32), geometry_info


# ============================================================
# 五、为第2问自动选取“适中”的镜面窗口
# ============================================================

def search_window_for_free_region(mirror_img_arr, canvas_w, canvas_h, target_ratio=0.34):
    """
    第2问不希望反射有效区吞掉整张纸，否则纸面难以保留独立意义。
    因此这里自动搜索镜面窗口参数，使有效区面积比例落在比较合理的范围。

    搜索准则：
    - 有效区面积比例接近 target_ratio
    - 同时镜面窗口不要过窄或过矮
    """
    candidates = []

    for theta_half_deg in [38, 45, 52, 58, 64, 70]:
        for z1 in [0.14, 0.18, 0.22, 0.26]:
            for z2 in [0.76, 0.82, 0.88, 0.92]:
                if z2 <= z1:
                    continue
                _, mask, info = project_mirror_target_to_paper(
                    mirror_img_arr,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    orientation="auto",
                    theta_half_deg=theta_half_deg,
                    z_frac_min=z1,
                    z_frac_max=z2,
                    target_active_ratio=target_ratio,
                )
                ratio = info["active_ratio"]

                # 惩罚太偏离目标的窗口
                score = abs(ratio - target_ratio)

                # 适度惩罚特别窄的窗口
                score += 0.002 * abs(theta_half_deg - 58)

                candidates.append((score, theta_half_deg, z1, z2, ratio))

    candidates.sort(key=lambda x: x[0])
    best = candidates[0]

    return {
        "theta_half_deg": best[1],
        "z_frac_min": best[2],
        "z_frac_max": best[3],
        "active_ratio": best[4],
        "search_table": pd.DataFrame(
            candidates,
            columns=["score", "theta_half_deg", "z_frac_min", "z_frac_max", "active_ratio"]
        )
    }


# ============================================================
# 六、纸面自由区中的“有意义图案”构造
# ============================================================

def place_center_framed_image(canvas_w, canvas_h, base_img, mode="portrait"):
    """
    生成纸面自由区的主图构图：
    - 不是简单把图铺满整页
    - 而是在纸面中央放置一幅带边框、带轻微阴影的图
    - 这样更符合第2问“纸面整体仍有意义”的设计思路

    返回：
        base_canvas  : 纸面主图层
        bbox         : 主图实际放置区域
    """
    bg = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    bg[:] = np.array([246, 243, 236], dtype=np.float32) / 255.0  # 温和纸张色

    # 根据页面方向控制主图尺寸
    if mode == "portrait":
        box_w = int(canvas_w * 0.48)
        box_h = int(canvas_h * 0.56)
    else:
        box_w = int(canvas_w * 0.44)
        box_h = int(canvas_h * 0.54)

    # 保持原图比例缩放
    w, h = base_img.size
    scale = min(box_w / w, box_h / h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    img_resized = base_img.resize(new_size, Image.LANCZOS)

    # 做一个白边框
    framed = ImageOps.expand(img_resized, border=10, fill=(250, 250, 248))

    # 轻微阴影
    shadow = Image.new("RGBA", (framed.size[0] + 18, framed.size[1] + 18), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)
    draw.rounded_rectangle(
        [8, 8, shadow.size[0] - 1, shadow.size[1] - 1],
        radius=16,
        fill=(0, 0, 0, 55)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))

    # 合成到底图
    base = Image.fromarray(np.clip(bg * 255, 0, 255).astype(np.uint8)).convert("RGBA")

    cx = canvas_w // 2
    cy = canvas_h // 2

    shadow_x = cx - shadow.size[0] // 2
    shadow_y = cy - shadow.size[1] // 2 + 8
    base.alpha_composite(shadow, (shadow_x, shadow_y))

    frame_x = cx - framed.size[0] // 2
    frame_y = cy - framed.size[1] // 2
    base.alpha_composite(framed.convert("RGBA"), (frame_x, frame_y))

    out = np.asarray(base.convert("RGB")).astype(np.float32) / 255.0

    bbox = {
        "x1": frame_x,
        "y1": frame_y,
        "x2": frame_x + framed.size[0],
        "y2": frame_y + framed.size[1],
    }
    return out, bbox


def add_soft_corner_decor(base_canvas):
    """
    给纸面自由区再加一点轻微装饰，增强“整幅纸本身有意义”的观感。
    装饰非常轻，不影响主要内容。
    """
    img = Image.fromarray(np.clip(base_canvas * 255, 0, 255).astype(np.uint8)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    # 四角轻微装饰弧线/圆点
    color1 = (150, 130, 110, 45)
    color2 = (90, 80, 70, 35)

    # 左上
    draw.arc([25, 25, 140, 140], start=10, end=110, fill=color1, width=4)
    draw.ellipse([38, 38, 50, 50], fill=color2)

    # 右上
    draw.arc([w - 140, 25, w - 25, 140], start=70, end=170, fill=color1, width=4)
    draw.ellipse([w - 50, 38, w - 38, 50], fill=color2)

    # 左下
    draw.arc([25, h - 140, 140, h - 25], start=250, end=350, fill=color1, width=4)
    draw.ellipse([38, h - 50, 50, h - 38], fill=color2)

    # 右下
    draw.arc([w - 140, h - 140, w - 25, h - 25], start=190, end=290, fill=color1, width=4)
    draw.ellipse([w - 50, h - 50, w - 38, h - 38], fill=color2)

    return np.asarray(img.convert("RGB")).astype(np.float32) / 255.0


# ============================================================
# 七、融合：把“反射有效区图层”与“纸面主图层”整合起来
# ============================================================

def smooth_blend(base_canvas, active_layer, active_mask, blur_radius=16):
    """
    第2问的关键不是生硬拼接，而是让纸面图案在视觉上成为一幅整体。
    这里采用平滑过渡掩膜实现自然连接。

    active_mask 表示镜面成像必须保留的区域；
    在边界附近做高斯模糊，相当于构造一条平滑过渡带。
    """
    mask_img = Image.fromarray(np.clip(active_mask * 255, 0, 255).astype(np.uint8))
    mask_blur = mask_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    alpha = np.asarray(mask_blur).astype(np.float32) / 255.0
    alpha = alpha[:, :, None]

    # 对于 mask 之外，active_layer 没有值，这里先用 base 填补，避免边缘黑洞
    active_filled = active_layer.copy()
    zero_mask = (active_mask < 1e-8)
    active_filled[zero_mask] = base_canvas[zero_mask]

    out = base_canvas * (1.0 - alpha) + active_filled * alpha
    out = np.clip(out, 0.0, 1.0)
    return out, alpha[:, :, 0]


# ============================================================
# 八、重建镜面预览与误差分析
# ============================================================

def reconstruct_mirror_from_paper(final_paper, xp, yp, target_shape):
    """
    按同一套映射点，从最终纸面图中再采样，得到镜面预览图
    """
    h, w = target_shape[:2]
    sampled = bilinear_sample(final_paper, xp.ravel(), yp.ravel())
    recon = sampled.reshape(h, w, 3)
    return recon


def compute_reconstruction_metrics(target_arr, recon_arr):
    """
    用真实计算得到的指标评价镜面预览与目标图的一致程度
    这些数值都由脚本真实计算，不是人为假设。
    """
    diff = recon_arr - target_arr
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))

    if mse < 1e-12:
        psnr = float("inf")
    else:
        psnr = 10.0 * math.log10(1.0 / mse)

    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "diff_map": np.mean(np.abs(diff), axis=2)
    }


# ============================================================
# 九、单个实验场景的完整执行流程
# ============================================================

def run_scenario(
    scenario_name,
    paper_semantic_img,
    mirror_target_img,
    orientation="portrait",
    target_active_ratio=0.34,
):
    """
    完整执行一个第2问实验场景：
    1. 构造纸面主图（自由设计区）
    2. 搜索合适的镜面窗口，保留自由区
    3. 把镜面目标逆映射到纸面有效区
    4. 融合成最终纸面图案
    5. 再从纸面图案重建镜面预览
    6. 输出图、表、结果文件
    """
    # --------------------------------------------------------
    # 1) 页面尺寸：A4 方向按当前场景设置
    # --------------------------------------------------------
    if orientation == "portrait":
        a4_w_mm, a4_h_mm = 210.0, 297.0
    else:
        a4_w_mm, a4_h_mm = 297.0, 210.0

    ppm = 6.2  # 像素/毫米，兼顾精度与速度
    canvas_w = int(round(a4_w_mm * ppm))
    canvas_h = int(round(a4_h_mm * ppm))

    # --------------------------------------------------------
    # 2) 输入预处理
    # --------------------------------------------------------
    paper_semantic_img = resize_long_edge(paper_semantic_img, target_long_edge=820)
    mirror_target_img = resize_long_edge(mirror_target_img, target_long_edge=720)

    # 镜面目标做适度简化，更符合第2问结构可读性分析
    mode = "portrait" if mirror_target_img.size[1] >= mirror_target_img.size[0] else "general"
    mirror_target_img = simplify_for_mirror_target(mirror_target_img, mode=mode)

    paper_semantic_arr = np_img(paper_semantic_img)
    mirror_target_arr = np_img(mirror_target_img)

    # --------------------------------------------------------
    # 3) 构造纸面主图层（自由区里的“有意义图案”）
    # --------------------------------------------------------
    base_canvas, base_bbox = place_center_framed_image(
        canvas_w, canvas_h, paper_semantic_img, mode=orientation
    )
    base_canvas = add_soft_corner_decor(base_canvas)

    # --------------------------------------------------------
    # 4) 搜索镜面窗口，使有效区面积适中
    # --------------------------------------------------------
    search_result = search_window_for_free_region(
        mirror_target_arr, canvas_w, canvas_h, target_ratio=target_active_ratio
    )
    theta_half_deg = search_result["theta_half_deg"]
    z_frac_min = search_result["z_frac_min"]
    z_frac_max = search_result["z_frac_max"]

    # --------------------------------------------------------
    # 5) 把镜面图案投影到纸面有效区
    # --------------------------------------------------------
    active_layer, active_mask, geo = project_mirror_target_to_paper(
        mirror_target_arr,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        orientation=orientation,
        theta_half_deg=theta_half_deg,
        z_frac_min=z_frac_min,
        z_frac_max=z_frac_max,
        target_active_ratio=target_active_ratio,
    )

    # --------------------------------------------------------
    # 6) 融合：形成最终纸面设计图
    # --------------------------------------------------------
    final_paper, alpha = smooth_blend(
        base_canvas, active_layer, active_mask, blur_radius=18
    )

    # --------------------------------------------------------
    # 7) 镜面预览重建
    # --------------------------------------------------------
    recon = reconstruct_mirror_from_paper(
        final_paper,
        xp=geo["xp"],
        yp=geo["yp"],
        target_shape=mirror_target_arr.shape
    )

    metrics = compute_reconstruction_metrics(mirror_target_arr, recon)

    # --------------------------------------------------------
    # 8) 数据汇总
    # --------------------------------------------------------
    summary_df = pd.DataFrame([{
        "场景": scenario_name,
        "A4方向": "竖放" if orientation == "portrait" else "横放",
        "画布尺寸(px)": f"{canvas_w}×{canvas_h}",
        "纸面主图尺寸": f"{paper_semantic_img.size[0]}×{paper_semantic_img.size[1]}",
        "镜面目标尺寸": f"{mirror_target_img.size[0]}×{mirror_target_img.size[1]}",
        "镜面目标高宽比 h/w": round(geo["aspect_h_w"], 4),
        "建议圆柱高径比 H/R": round(geo["H_over_R"], 4),
        "观察距离与半径比 D/R": round(geo["D_over_R"], 4),
        "观察高度与圆柱高比 h_e/H": round(geo["h_e_over_H"], 4),
        "镜面半角(度)": round(geo["theta_half_deg"], 2),
        "高度区间下界": round(geo["z_frac_min"], 4),
        "高度区间上界": round(geo["z_frac_max"], 4),
        "有效区面积占比": round(float(active_mask.mean()), 4),
        "自由区面积占比": round(float(1.0 - active_mask.mean()), 4),
        "镜面重建MSE": round(metrics["mse"], 6),
        "镜面重建MAE": round(metrics["mae"], 6),
        "镜面重建PSNR": round(metrics["psnr"], 4) if np.isfinite(metrics["psnr"]) else "inf"
    }])

    # 抽样保存一些映射点，便于写论文
    sample_rows = []
    h_m, w_m, _ = mirror_target_arr.shape
    sample_idx_y = np.linspace(0, h_m - 1, 10).astype(int)
    sample_idx_x = np.linspace(0, w_m - 1, 10).astype(int)

    for iy in sample_idx_y:
        for ix in sample_idx_x:
            sample_rows.append({
                "场景": scenario_name,
                "目标图列ix": int(ix),
                "目标图行iy": int(iy),
                "纸面x(px)": round(float(geo["xp"][iy, ix]), 3),
                "纸面y(px)": round(float(geo["yp"][iy, ix]), 3),
            })

    map_df = pd.DataFrame(sample_rows)

    # --------------------------------------------------------
    # 9) 保存文件
    # --------------------------------------------------------
    prefix = scenario_name.replace(" ", "_")

    Image.fromarray(np.clip(base_canvas * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_纸面主图.png")
    Image.fromarray(np.clip(active_layer * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_反射有效区图层.png")
    Image.fromarray(np.clip(active_mask * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_有效区掩膜.png")
    Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_过渡权重图.png")
    Image.fromarray(np.clip(final_paper * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_最终纸面设计图.png")
    Image.fromarray(np.clip(mirror_target_arr * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_镜面目标图.png")
    Image.fromarray(np.clip(recon * 255, 0, 255).astype(np.uint8)).save(f"{prefix}_镜面重建预览.png")

    diff_map = metrics["diff_map"]
    plt.imsave(f"{prefix}_镜面误差热图.png", diff_map, cmap="magma")

    summary_df.to_csv(f"{prefix}_参数结果.csv", index=False, encoding="utf-8-sig")
    map_df.to_csv(f"{prefix}_映射样本点.csv", index=False, encoding="utf-8-sig")
    search_result["search_table"].to_csv(f"{prefix}_窗口搜索记录.csv", index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # 10) 显示图像
    # --------------------------------------------------------
    fig = plt.figure(figsize=(18, 12), facecolor="#f5f5f5")
    gs = fig.add_gridspec(2, 4, hspace=0.22, wspace=0.10)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.asarray(paper_semantic_img))
    ax1.set_title(f"{scenario_name}\n纸面主图来源")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(np.asarray(mirror_target_img))
    ax2.set_title(f"{scenario_name}\n镜面目标图")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(active_mask, cmap="magma")
    ax3.set_title(f"{scenario_name}\n反射有效区掩膜")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow(alpha, cmap="viridis")
    ax4.set_title(f"{scenario_name}\n过渡权重图")
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(np.asarray((base_canvas * 255).astype(np.uint8)))
    ax5.set_title(f"{scenario_name}\n纸面主图层")
    ax5.axis("off")

    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow(np.asarray((active_layer * 255).astype(np.uint8)))
    ax6.set_title(f"{scenario_name}\n反射有效区图层")
    ax6.axis("off")

    ax7 = fig.add_subplot(gs[1, 2])
    ax7.imshow(np.asarray((final_paper * 255).astype(np.uint8)))
    ax7.set_title(f"{scenario_name}\n最终纸面设计图")
    ax7.axis("off")

    ax8 = fig.add_subplot(gs[1, 3])
    ax8.imshow(np.asarray((recon * 255).astype(np.uint8)))
    ax8.set_title(f"{scenario_name}\n镜面重建预览")
    ax8.axis("off")

    plt.show()

    # 单独显示误差热图
    plt.figure(figsize=(6, 5))
    plt.imshow(diff_map, cmap="magma")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f"{scenario_name}：镜面重建误差热图")
    plt.axis("off")
    plt.show()

    # --------------------------------------------------------
    # 11) 显示表格数据
    # --------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"{scenario_name} 参数结果")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 90)
    print(f"{scenario_name} 映射样本点（前20行）")
    print("=" * 90)
    print(map_df.head(20).to_string(index=False))

    print("\n" + "=" * 90)
    print(f"{scenario_name} 镜面窗口搜索记录（前15行）")
    print("=" * 90)
    print(search_result["search_table"].head(15).to_string(index=False))

    return {
        "summary_df": summary_df,
        "map_df": map_df,
        "search_df": search_result["search_table"],
    }


# ============================================================
# 十、主程序
# ============================================================

def main():
    setup_matplotlib()

    print("当前工作目录：", os.getcwd())

    fig3_path = find_existing_file(["图3.png", "fig3.png", "Figure3.png"])
    fig4_path = find_existing_file(["图4.png", "fig4.png", "Figure4.png"])

    if fig3_path is None or fig4_path is None:
        raise FileNotFoundError(
            "未找到 图3.png 或 图4.png。\n"
            "请把两张图片放在当前目录，或确认它们位于 /mnt/data。"
        )

    print("找到文件：")
    print("图3 ->", fig3_path)
    print("图4 ->", fig4_path)

    fig3 = load_rgb_image(fig3_path)
    fig4 = load_rgb_image(fig4_path)

    # 图4做主体优先裁切，更符合“纸面自由区主图”或“镜面目标简化”的思路
    fig4_crop, fig4_box, fig4_area_ratio = auto_crop_subject_by_border(fig4)

    print("\n图4自动裁切框：", fig4_box)
    print("图4裁切面积占原图比例：", round(fig4_area_ratio, 4))

    # --------------------------------------------------------
    # 情形A：镜面图案不预先指定
    # 设计策略：
    # - 纸面主图：图3（蒙娜丽莎），作为自由设计区主体
    # - 镜面目标：图4裁切猫图，我们主动选择它作为镜面图案
    # 这样可直接展示：两者相互独立，但都具有明确意义
    # --------------------------------------------------------
    result_A = run_scenario(
        scenario_name="情形A_镜面图案不预先指定",
        paper_semantic_img=fig3,
        mirror_target_img=fig4_crop,
        orientation="portrait",
        target_active_ratio=0.33
    )

    # --------------------------------------------------------
    # 情形B：镜面图案已指定
    # 设计策略：
    # - 指定镜面图案：图3（蒙娜丽莎）
    # - 纸面主图：图4裁切猫图
    # 这样可直接展示：镜面目标固定时，纸面仍能保持整体有意义
    # --------------------------------------------------------
    result_B = run_scenario(
        scenario_name="情形B_镜面图案已指定",
        paper_semantic_img=fig4_crop,
        mirror_target_img=fig3,
        orientation="landscape",
        target_active_ratio=0.35
    )

    # --------------------------------------------------------
    # 汇总输出
    # --------------------------------------------------------
    all_summary = pd.concat(
        [result_A["summary_df"], result_B["summary_df"]],
        ignore_index=True
    )
    all_summary.to_csv("问题2_总体参数汇总.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 90)
    print("问题2总体参数汇总")
    print("=" * 90)
    print(all_summary.to_string(index=False))

    # 再做一个简洁的对比图
    categories = ["有效区面积占比", "自由区面积占比", "镜面重建MAE"]
    a_vals = [
        float(all_summary.loc[0, "有效区面积占比"]),
        float(all_summary.loc[0, "自由区面积占比"]),
        float(all_summary.loc[0, "镜面重建MAE"])
    ]
    b_vals = [
        float(all_summary.loc[1, "有效区面积占比"]),
        float(all_summary.loc[1, "自由区面积占比"]),
        float(all_summary.loc[1, "镜面重建MAE"])
    ]

    x = np.arange(len(categories))
    width = 0.34

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, a_vals, width=width, label="情形A", alpha=0.9)
    plt.bar(x + width / 2, b_vals, width=width, label="情形B", alpha=0.9)
    plt.xticks(x, categories)
    plt.ylabel("数值")
    plt.title("问题2两类情形对比")
    plt.legend()
    plt.tight_layout()
    plt.savefig("问题2_两类情形对比图.png", dpi=220)
    plt.show()

    print("\n所有结果文件已保存到当前目录。")


if __name__ == "__main__":
    main()