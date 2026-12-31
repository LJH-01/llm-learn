"""
将 MLP 的网络结构可视化为 SVG 图片（零第三方依赖，仅用标准库）。

图中的信息全部来自真实模型参数：
    - 圆圈   = 神经元（半径固定）
    - 连线   = 权重 w，蓝色表示正权重、红色表示负权重
    - 线宽   = |w| 的大小，越宽说明该连接越"重要"
    - 透明度 = |w| 的大小，越透明说明权重越接近 0

运行：
    python micrograd-comment/code/visualize_mlp.py

输出：
    micrograd-comment/code/mlp_shape.svg
"""

import os
import random
import sys

# 让脚本无论从哪里运行都能 import 到同级的 micrograd 包
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
# nn.py 内部用的是 `from engine import Value`（绝对导入），必须再补上包目录
sys.path.insert(0, os.path.join(CODE_DIR, "micrograd"))

from micrograd.nn import MLP

# ---------------------------------------------------------------- 超参数
NIN = 2
NOUTS = [8, 4, 1]
SEED = 42

W, H = 1040, 820          # 画布尺寸
MARGIN_X = 150            # 左右边距
TOP, BOTTOM = 170, 120    # 上下留白（给标题、图例、注释）
V_GAP = 58                # 同层神经元之间的垂直间距
R = 16                    # 神经元半径

BG = "#0b1220"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
POS = "#3b82f6"           # 正权重：蓝
NEG = "#ef4444"           # 负权重：红

# 每层的主题色：输入层绿、隐藏层蓝、输出层橙
LAYER_COLORS = ["#34d399", "#38bdf8", "#38bdf8", "#fbbf24"]


def to_float(v):
    """把 Value 对象或普通数字统一转成 float。"""
    return float(getattr(v, "data", v))


def build_model():
    random.seed(SEED)
    return MLP(NIN, NOUTS)


# ---------------------------------------------------------------- 布局计算
def layout(sizes):
    n_layers = len(sizes)
    xs = [MARGIN_X + i * (W - 2 * MARGIN_X) / (n_layers - 1) for i in range(n_layers)]

    center_y = (TOP + (H - BOTTOM)) / 2
    ys = []
    for n in sizes:
        span = (n - 1) * V_GAP
        top = center_y - span / 2
        ys.append([top + i * V_GAP for i in range(n)])
    return xs, ys


# ---------------------------------------------------------------- SVG 片段
def svg_line(x1, y1, x2, y2, w):
    color = POS if w >= 0 else NEG
    mag = min(abs(w), 1.0)
    width = 0.6 + 3.2 * mag
    opacity = 0.18 + 0.62 * mag
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" '
        f'stroke-opacity="{opacity:.2f}" stroke-linecap="round"/>'
    )


def svg_node(cx, cy, color, label=""):
    parts = [
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R}" '
        f'fill="#111c34" stroke="{color}" stroke-width="2.5"/>'
    ]
    if label:
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 5:.1f}" fill="{color}" font-size="13" '
            f'text-anchor="middle" font-style="italic">{label}</text>'
        )
    return "".join(parts)


def svg_text(x, y, s, size=14, color=TEXT, weight="normal", anchor="middle"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
    )


# ---------------------------------------------------------------- 主流程
def render(model, path):
    sizes = [NIN] + NOUTS
    xs, ys = layout(sizes)
    out = []

    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">'
    )
    out.append(f'<rect width="{W}" height="{H}" fill="{BG}"/>')

    # 标题
    out.append(svg_text(W / 2, 56, f"MLP({NIN}, {NOUTS})  网络结构图", 26, TEXT, "600"))
    total_params = sum(len(l.parameters()) for l in model.layers)
    out.append(
        svg_text(
            W / 2, 88,
            f"{len(sizes)} 层（输入 + 2 隐藏 + 输出） · 共 {total_params} 个可学习参数",
            14, MUTED,
        )
    )

    # 连线（先画，保证在节点下层）
    for li in range(len(sizes) - 1):
        layer = model.layers[li]
        for j, neuron in enumerate(layer.neurons):
            for i, wv in enumerate(neuron.w):
                out.append(
                    svg_line(xs[li], ys[li][i], xs[li + 1], ys[li + 1][j], to_float(wv))
                )

    # 节点
    for li, n in enumerate(sizes):
        color = LAYER_COLORS[li]
        for k, y in enumerate(ys[li]):
            label = ""
            if li == 0:
                label = f"x{k + 1}"
            elif li == len(sizes) - 1:
                label = "y"
            out.append(svg_node(xs[li], y, color, label))

    # 层标签
    names = ["输入层", "隐藏层 1", "隐藏层 2", "输出层"]
    subs = [
        f"{NIN} 维输入",
        f"{NIN}×{NOUTS[0]} + {NOUTS[0]} = {NIN * NOUTS[0] + NOUTS[0]} 参数 · ReLU",
        f"{NOUTS[0]}×{NOUTS[1]} + {NOUTS[1]} = {NOUTS[0] * NOUTS[1] + NOUTS[1]} 参数 · ReLU",
        f"{NOUTS[1]}×{NOUTS[2]} + {NOUTS[2]} = {NOUTS[1] * NOUTS[2] + NOUTS[2]} 参数 · Linear",
    ]
    for i, (x, ys_i) in enumerate(zip(xs, ys)):
        ty = min(ys_i) - 44
        out.append(svg_text(x, ty, names[i], 16, LAYER_COLORS[i], "600"))
        out.append(svg_text(x, ty + 22, subs[i], 12, MUTED))

    # 图例
    lx, ly = W - 300, H - 74
    out.append(f'<rect x="{lx - 20}" y="{ly - 30}" width="300" height="76" rx="10" '
               f'fill="#111c34" stroke="#1e293b"/>')
    out.append(svg_line(lx, ly - 10, lx + 46, ly - 10, 1.0))
    out.append(svg_text(lx + 56, ly - 5, "正权重 (w > 0)", 12, MUTED, anchor="start"))
    out.append(svg_line(lx, ly + 14, lx + 46, ly + 14, -1.0))
    out.append(svg_text(lx + 56, ly + 19, "负权重 (w < 0)", 12, MUTED, anchor="start"))
    out.append(svg_text(lx, ly + 42, "线宽 / 不透明度 ∝ |w|", 12, MUTED, anchor="start"))

    out.append("</svg>")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path


if __name__ == "__main__":
    model = build_model()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlp_shape.svg")
    render(model, out_path)
    print(f"已生成: {out_path}")
    print(model)
