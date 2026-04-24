# -*- coding: utf-8 -*-
"""
问题1：圆柱镜面反射图案设计
------------------------------------------------------------
这份脚本做的事情：

1. 读取图3、图4参考图
2. 根据前面给出的解题思路，建立“镜面参数域 -> 纸面图案”的反射逆映射
3. 自动给出图3、图4的纸张摆放建议（竖放 / 横放）
4. 生成纸面设计图、有效区域图、镜面重建预览图
5. 保存所有结果到当前目录，并把过程数据和图片都显示出来

说明：
- 这份代码偏“脚本化”，不是工程化项目结构
- 为了保证可运行性，代码内部采用“归一化几何 + 映射后缩放到A4”的实现方式
- 这样既保留了问题1中的核心几何关系，也避免了题目未给定唯一观察距离时强行假设唯一毫米数值
"""

import os
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image, ImageFilter, ImageOps


# ============================================================
# 一、基础设置：中文、负号、显示风格
# ============================================================

def setup_matplotlib_for_chinese():
    """
    解决两个常见问题：
    1. matplotlib 中文乱码
    2. 负号显示成方块
    """
    candidate_fonts = [
        "SimHei",               # 黑体（Windows常见）
        "Microsoft YaHei",      # 微软雅黑
        "Noto Sans CJK SC",     # Noto CJK
        "Source Han Sans SC",   # 思源黑体
        "WenQuanYi Zen Hei",    # 文泉驿
        "PingFang SC",          # macOS 常见
        "Arial Unicode MS"
    ]

    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in candidate_fonts:
        if name in available:
            chosen = name
            break

    if chosen is not None:
        plt.rcParams["font.sans-serif"] = [chosen]
    else:
        # 如果实在没有中文字体，也尽量不报错
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 220
    plt.rcParams["figure.facecolor"] = "#f7f7f7"
    plt.rcParams["axes.facecolor"] = "#fcfcfc"
    plt.rcParams["axes.edgecolor"] = "#bbbbbb"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["xtick.color"] = "#444444"
    plt.rcParams["ytick.color"] = "#444444"


# ============================================================
# 二、文件读取与简单预处理
# ============================================================

def find_existing_file(candidates):
    """
    在当前目录和 /mnt/data 中查找文件。
    这样既方便你本地运行，也兼容当前对话环境。
    """
    search_roots = [Path("."), Path("/mnt/data")]
    for root in search_roots:
        for name in candidates:
            p = root / name
            if p.exists():
                return str(p.resolve())
    return None


def load_rgb_image(path):
    """读取 RGB 图像"""
    img = Image.open(path).convert("RGB")
    return img


def resize_long_edge(img, target_long_edge=700):
    """
    控制输入尺寸，避免太大太慢，同时保证结果足够清晰
    """
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= target_long_edge:
        return img
    scale = target_long_edge / long_edge
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return img.resize(new_size, Image.LANCZOS)


def auto_crop_by_border_background(img, threshold=38, pad=12):
    """
    针对像图4这种大面积背景色图像，做一个简单而稳健的自动裁切。
    思路：
    - 取四周边框颜色的中位数作为背景估计
    - 按颜色距离找前景
    - 得到前景包围盒后稍微外扩一点
    """
    arr = np.asarray(img).astype(np.float32)
    h, w, _ = arr.shape

    # 取四边若干像素，估计背景颜色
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
        # 找不到明显前景就不裁切
        return img, (0, 0, w, h), 1.0

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    crop = img.crop((x1, y1, x2, y2))
    area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)

    return crop, (x1, y1, x2, y2), area_ratio


def light_simplify_image(img, mode="portrait"):
    """
    题目允许对图案做适度艺术加工或简化。
    这里做的是非常轻量的图像简化：
    - 自动对比度
    - 很轻的模糊
    - 再轻微锐化
    目的不是“改图”，而是让逆映射后的纸面纹理更稳定。
    """
    out = ImageOps.autocontrast(img, cutoff=1)

    if mode == "portrait":
        out = out.filter(ImageFilter.GaussianBlur(radius=0.7))
    else:
        out = out.filter(ImageFilter.GaussianBlur(radius=0.5))

    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=3))
    return out


# ============================================================
# 三、问题1核心：圆柱镜面反射逆映射
# ============================================================

def reflection_inverse_map(theta, z, R, H, D, h_e):
    """
    精确反射逆映射：
    纸面位于 z=0
    圆柱轴线穿过原点，底面中心为 (0,0,0)
    圆柱侧面点：
        Q(theta, z) = (R cosθ, R sinθ, z)
    观察者位置：
        E = (D, 0, h_e)

    根据反射定律：
        入射方向 = 出射方向关于切平面的镜面对称
    最终求出镜面点对应的纸面点 P(theta, z)

    返回：
        x, y  （纸面上的二维坐标，单位是归一化几何单位）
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

    # 指向观察者的方向 m = E - Q
    mx = D - Qx
    my = 0.0 - Qy
    mz = h_e - Qz

    # 点乘 m · n
    mdotn = mx * nx + my * ny + mz * nz

    # 入射方向 l = m - 2 (m·n) n
    lx = mx - 2.0 * mdotn * nx
    ly = my - 2.0 * mdotn * ny
    lz = mz - 2.0 * mdotn * nz   # 这里 nz=0，因此 lz = mz

    # 直线 Q - t l 与 z=0 相交
    # 由 Qz - t * lz = 0 得 t = z / (h_e - z)
    # 为避免数值问题，加一个极小量
    denom = np.maximum(h_e - z, 1e-8)
    t = z / denom

    x = Qx - t * lx
    y = Qy - t * ly
    return x, y


def build_target_parameter_grid(img_arr, theta_min=-np.pi/2, theta_max=np.pi/2):
    """
    把参考图像像素映射到镜面参数域：
        u -> theta
        v -> z
    对应前面建模中的：
        theta = theta_min + (theta_max - theta_min) * u
        z = H * (1 - v)

    返回：
        theta_grid, v_grid, u_grid
    """
    h, w, _ = img_arr.shape

    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h

    U, V = np.meshgrid(u, v)
    Theta = theta_min + (theta_max - theta_min) * U
    return Theta, V, U


def bilinear_splat(canvas_sum, canvas_wgt, x, y, colors):
    """
    把“目标图像颜色”按映射结果投到纸面画布上。
    这里用双线性散点累加（bilinear splat），比简单最近邻更平滑。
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

    for offset_x, offset_y, ww in [(0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)]:
        np.add.at(canvas_wgt, (y0 + offset_y, x0 + offset_x), ww)
        for ch in range(3):
            np.add.at(canvas_sum[:, :, ch], (y0 + offset_y, x0 + offset_x), c[:, ch] * ww)


def bilinear_sample(img_arr, x, y):
    """
    从纸面图案中再采样，重建一个镜面预览图。
    这样可以直观看到：纸面设计图经过同一映射回采样后，能否重现镜面参考图。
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
# 四、单个案例的完整处理流程
# ============================================================

def design_one_case(case_name, img, orientation="portrait", do_auto_crop=False):
    """
    对单个案例（图3或图4）完成：
    - 预处理
    - 参数计算
    - 纸面图案生成
    - 结果重建
    - 数据保存与展示
    """
    original_img = img.copy()
    original_w, original_h = original_img.size

    # 1) 裁切策略：图3保留整幅，图4做主体优先裁切
    if do_auto_crop:
        cropped_img, crop_box, area_ratio = auto_crop_by_border_background(original_img)
    else:
        cropped_img = original_img.copy()
        crop_box = (0, 0, original_w, original_h)
        area_ratio = 1.0

    # 2) 为了速度与显示效果，限制输入长边
    cropped_img = resize_long_edge(cropped_img, target_long_edge=720)

    # 3) 轻量简化处理
    if orientation == "portrait":
        processed_img = light_simplify_image(cropped_img, mode="portrait")
    else:
        processed_img = light_simplify_image(cropped_img, mode="landscape")

    img_arr = np.asarray(processed_img).astype(np.float32) / 255.0
    h, w, _ = img_arr.shape

    # 4) 图像纵横比，给出 H/R 关系
    # 按前面解题思路：若可见角域近似为前半圆柱，则 H/(2R) ≈ 图像高宽比
    # 即：H/R ≈ 2 * (h/w)
    aspect = h / w
    H_over_R = 2.0 * aspect

    # 5) A4纸张设置
    a4_portrait_mm = (210.0, 297.0)
    a4_landscape_mm = (297.0, 210.0)
    a4_w_mm, a4_h_mm = a4_portrait_mm if orientation == "portrait" else a4_landscape_mm

    # 当前脚本用中等分辨率生成A4图
    ppm = 6.0   # 每毫米多少像素，兼顾清晰和速度
    canvas_w = int(round(a4_w_mm * ppm))
    canvas_h = int(round(a4_h_mm * ppm))
    margin_mm = 12.0
    margin_px = margin_mm * ppm

    center_mm = (a4_w_mm / 2.0, a4_h_mm / 2.0)
    center_px = np.array([canvas_w / 2.0, canvas_h / 2.0])

    # 6) 归一化几何参数
    # 这里不直接强行指定唯一物理毫米值，而是：
    # - 先取一个归一化圆柱半径 R=1
    # - 用图像高宽比决定 H/R
    # - 用一个稳定的观察配置生成纸面扭曲
    # - 再整体缩放到A4中
    R = 1.0
    H = H_over_R * R

    # 观察者设置：取稳定、不过分极端的一组相对位置
    D = 6.0 * R
    h_e = 1.45 * H

    # 7) 建立“参考图像 -> 镜面参数域”的对应
    Theta, V, U = build_target_parameter_grid(img_arr, theta_min=-np.pi/2, theta_max=np.pi/2)
    Z = H * (1.0 - V)

    # 8) 反射逆映射：把镜面参数域写回纸面
    x_raw, y_raw = reflection_inverse_map(Theta, Z, R=R, H=H, D=D, h_e=h_e)

    # 9) 把归一化几何坐标缩放并居中到A4纸张范围
    x_min, x_max = x_raw.min(), x_raw.max()
    y_min, y_max = y_raw.min(), y_raw.max()

    raw_w = x_max - x_min
    raw_h = y_max - y_min

    # 等比例缩放到纸张内边距以内
    scale = min((canvas_w - 2 * margin_px) / raw_w,
                (canvas_h - 2 * margin_px) / raw_h)

    x_mid = (x_min + x_max) / 2.0
    y_mid = (y_min + y_max) / 2.0

    # 映射到像素画布，注意 y 轴方向翻转，使显示更自然
    xp = (x_raw - x_mid) * scale + center_px[0]
    yp = center_px[1] - (y_raw - y_mid) * scale

    # 10) 纸面画布初始化
    paper_bg = np.array([245, 243, 236], dtype=np.float32) / 255.0
    canvas_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas_wgt = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    # 11) 双线性投影到纸面
    colors = img_arr.reshape(-1, 3)
    bilinear_splat(canvas_sum, canvas_wgt, xp.ravel(), yp.ravel(), colors)

    valid_mask = canvas_wgt > 1e-8
    paper_img = np.ones((canvas_h, canvas_w, 3), dtype=np.float32) * paper_bg[None, None, :]
    paper_img[valid_mask] = canvas_sum[valid_mask] / canvas_wgt[valid_mask, None]

    # 对纸面有效区域做很轻的平滑，使边缘更自然
    tmp = Image.fromarray(np.clip(paper_img * 255, 0, 255).astype(np.uint8))
    tmp = tmp.filter(ImageFilter.GaussianBlur(radius=0.6))
    paper_img = np.asarray(tmp).astype(np.float32) / 255.0

    # 再把无效区恢复为纸张背景色
    paper_img[~valid_mask] = paper_bg

    # 12) 做一个镜面“重建预览”
    # 方法：从最终纸面图中，按照同一映射位置再采样回来
    sample_x = xp.ravel()
    sample_y = yp.ravel()
    recon = bilinear_sample(paper_img, sample_x, sample_y).reshape(h, w, 3)

    # 13) 生成有效区域的可视化
    active_mask = valid_mask.astype(np.float32)

    # 14) 保存文件
    save_prefix = case_name

    original_path = f"{save_prefix}_原图.png"
    processed_path = f"{save_prefix}_预处理图.png"
    paper_path = f"{save_prefix}_纸面设计图.png"
    mask_path = f"{save_prefix}_有效区域图.png"
    recon_path = f"{save_prefix}_镜面重建预览.png"
    summary_csv = f"{save_prefix}_参数结果.csv"
    sample_csv = f"{save_prefix}_映射样本点.csv"

    original_img.save(original_path)
    processed_img.save(processed_path)

    Image.fromarray(np.clip(paper_img * 255, 0, 255).astype(np.uint8)).save(paper_path)
    Image.fromarray(np.clip(active_mask * 255, 0, 255).astype(np.uint8)).save(mask_path)
    Image.fromarray(np.clip(recon * 255, 0, 255).astype(np.uint8)).save(recon_path)

    # 15) 保存参数表
    summary = pd.DataFrame([{
        "案例": case_name,
        "原图尺寸": f"{original_w}×{original_h}",
        "裁切后尺寸": f"{w}×{h}",
        "裁切框(x1,y1,x2,y2)": str(crop_box),
        "裁切面积占原图比例": round(area_ratio, 4),
        "A4放置方式": "竖放" if orientation == "portrait" else "横放",
        "A4尺寸(mm)": f"{a4_w_mm}×{a4_h_mm}",
        "圆柱中心建议(mm)": str(center_mm),
        "图像高宽比 h/w": round(aspect, 4),
        "建议圆柱高径比 H/R": round(H_over_R, 4),
        "观察距离与半径比 D/R": round(D / R, 4),
        "观察高度与圆柱高比 h_e/H": round(h_e / H, 4),
        "缩放后有效区域像素覆盖率": round(valid_mask.mean(), 4)
    }])

    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # 同时保存若干映射样本点，方便论文中展示“镜面点 -> 纸面点”
    # 这里取规则采样，不保存全部像素，避免文件太大
    sample_rows = []
    sample_idx_y = np.linspace(0, h - 1, 12).astype(int)
    sample_idx_x = np.linspace(0, w - 1, 12).astype(int)

    for iy in sample_idx_y:
        for ix in sample_idx_x:
            u = (ix + 0.5) / w
            v = (iy + 0.5) / h
            theta = -np.pi / 2 + np.pi * u
            z = H * (1 - v)
            xr, yr = reflection_inverse_map(
                np.array([[theta]], dtype=np.float32),
                np.array([[z]], dtype=np.float32),
                R=R, H=H, D=D, h_e=h_e
            )
            xpp = (xr[0, 0] - x_mid) * scale + center_px[0]
            ypp = center_px[1] - (yr[0, 0] - y_mid) * scale
            sample_rows.append({
                "案例": case_name,
                "像素列ix": int(ix),
                "像素行iy": int(iy),
                "u": round(u, 4),
                "v": round(v, 4),
                "theta(rad)": round(float(theta), 6),
                "z(归一化)": round(float(z), 6),
                "纸面x(px)": round(float(xpp), 3),
                "纸面y(px)": round(float(ypp), 3)
            })

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(sample_csv, index=False, encoding="utf-8-sig")

    # 16) 展示结果图
    fig = plt.figure(figsize=(16, 11), facecolor="#f6f6f6")
    gs = fig.add_gridspec(2, 3, hspace=0.22, wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.asarray(original_img))
    ax1.set_title(f"{case_name}：原图")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(np.asarray(processed_img))
    ax2.set_title(f"{case_name}：预处理后目标图")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(active_mask, cmap="magma")
    ax3.set_title(f"{case_name}：纸面有效区域")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(np.asarray((paper_img * 255).astype(np.uint8)))
    ax4.set_title(f"{case_name}：生成的纸面设计图")
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(np.asarray((recon * 255).astype(np.uint8)))
    ax5.set_title(f"{case_name}：镜面重建预览")
    ax5.axis("off")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(np.asarray((paper_img * 255).astype(np.uint8)))
    # 叠加有效区域边界，便于论文中说明“反射有效区”
    try:
        ax6.contour(active_mask, levels=[0.5], colors=["#ffffff"], linewidths=1.0)
    except Exception:
        pass
    ax6.set_title(f"{case_name}：纸面设计图 + 有效区域边界")
    ax6.axis("off")

    fig.suptitle(
        f"{case_name} 问题1设计结果（A4{'竖放' if orientation == 'portrait' else '横放'}，圆柱居中）",
        fontsize=16,
        fontweight="bold"
    )
    plt.show()

    # 17) 输出数据表到屏幕
    print("\n" + "=" * 80)
    print(f"{case_name} 参数结果")
    print("=" * 80)
    print(summary.to_string(index=False))

    print("\n" + "=" * 80)
    print(f"{case_name} 映射样本点（前20行）")
    print("=" * 80)
    print(sample_df.head(20).to_string(index=False))

    # 18) 返回，便于主程序汇总
    return {
        "case_name": case_name,
        "summary": summary,
        "sample_df": sample_df,
        "paths": {
            "original": original_path,
            "processed": processed_path,
            "paper": paper_path,
            "mask": mask_path,
            "recon": recon_path,
            "summary_csv": summary_csv,
            "sample_csv": sample_csv
        }
    }


# ============================================================
# 五、主程序：图3、图4一起跑
# ============================================================

def main():
    setup_matplotlib_for_chinese()

    print("当前工作目录：", os.getcwd())

    # 对应附件中的图3、图4
    fig3_path = find_existing_file(["图3.png", "fig3.png", "Figure3.png"])
    fig4_path = find_existing_file(["图4.png", "fig4.png", "Figure4.png"])

    if fig3_path is None or fig4_path is None:
        raise FileNotFoundError(
            "没有找到 图3.png 或 图4.png。\n"
            "请把这两个文件放到当前目录，或者确认它们在 /mnt/data 中。"
        )

    print("找到文件：")
    print("图3 ->", fig3_path)
    print("图4 ->", fig4_path)

    img3 = load_rgb_image(fig3_path)
    img4 = load_rgb_image(fig4_path)

    # 图3：按前面的解题思路，保留整幅肖像，A4竖放
    result3 = design_one_case(
        case_name="图3",
        img=img3,
        orientation="portrait",
        do_auto_crop=False
    )

    # 图4：按前面的解题思路，主体优先裁切，A4横放
    result4 = design_one_case(
        case_name="图4",
        img=img4,
        orientation="landscape",
        do_auto_crop=True
    )

    # 汇总结果表
    total_summary = pd.concat([result3["summary"], result4["summary"]], ignore_index=True)
    total_summary.to_csv("问题1_总体参数汇总.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("问题1总体参数汇总")
    print("=" * 80)
    print(total_summary.to_string(index=False))

    # 保存一个简短 json 方便后续论文或脚本读取
    brief = {
        "图3": {
            "A4放置方式": total_summary.loc[0, "A4放置方式"],
            "圆柱中心建议(mm)": total_summary.loc[0, "圆柱中心建议(mm)"],
            "建议圆柱高径比 H/R": float(total_summary.loc[0, "建议圆柱高径比 H/R"]),
        },
        "图4": {
            "A4放置方式": total_summary.loc[1, "A4放置方式"],
            "圆柱中心建议(mm)": total_summary.loc[1, "圆柱中心建议(mm)"],
            "建议圆柱高径比 H/R": float(total_summary.loc[1, "建议圆柱高径比 H/R"]),
        }
    }
    with open("问题1_设计摘要.json", "w", encoding="utf-8") as f:
        json.dump(brief, f, ensure_ascii=False, indent=2)

    print("\n所有结果文件已保存到当前目录。")


if __name__ == "__main__":
    main()