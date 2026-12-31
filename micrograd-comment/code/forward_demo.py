"""
逐步演示 MLP 的前向传播（正向流程）。

为了让每一步都能手算核对，这里不使用随机权重，而是手工指定一个小网络
MLP(2, [2, 1]) 的全部权重：

    Layer 0:  2 → 2    y = ReLU(w·x + b)
    Layer 1:  2 → 1    y = w·x + b      （最后一层无激活）

运行：
    python micrograd-comment/code/forward_demo.py
"""

import os
import sys

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
# nn.py 内部用的是 `from engine import Value`（绝对导入），必须再补上包目录
sys.path.insert(0, os.path.join(CODE_DIR, "micrograd"))

from micrograd.engine import Value
from micrograd.nn import MLP


def build():
    """手工搭建 MLP(2, [2, 1])，并写入确定的权重。"""
    model = MLP(2, [2, 1])

    # Layer 0: 2 → 2（隐藏层，带 ReLU）
    model.layers[0].neurons[0].w = [Value(-0.5), Value(0.3)]
    model.layers[0].neurons[0].b = Value(-0.2)
    model.layers[0].neurons[1].w = [Value(-0.2), Value(0.8)]
    model.layers[0].neurons[1].b = Value(-0.4)

    # Layer 1: 2 → 1（输出层，线性）
    model.layers[1].neurons[0].w = [Value(0.6), Value(-0.7)]
    model.layers[1].neurons[0].b = Value(0.2)
    return model


def fmt(v):
    """统一打印成 +g 格式，方便核对正负号。"""
    return f"{v.data if isinstance(v, Value) else v:+g}"


def explain(neuron, x, name):
    """打印单个神经元 w·x + b (→ ReLU) 的逐步计算过程。"""
    print(f"  {name}:  w = [{', '.join(fmt(w) for w in neuron.w)}],"
          f"  b = {fmt(neuron.b)}")

    terms = []
    s = None
    for i, (wi, xi) in enumerate(zip(neuron.w, x)):
        prod = wi * xi
        terms.append(f"w{i}·x{i} = {fmt(wi)} × {fmt(xi)} = {fmt(prod)}")
        s = prod if s is None else s + prod

    for t in terms:
        print(f"    {t}")
    act = s + neuron.b
    print(f"    act = Σ(wi·xi) + b = {fmt(s)} + {fmt(neuron.b)} = {fmt(act)}")

    out = neuron(x)
    if neuron.nonlin:
        mark = "   <- 负数被截断为 0" if out.data == 0 else ""
        print(f"    out = ReLU({fmt(act)}) = {fmt(out)}{mark}")
    else:
        print(f"    out = act = {fmt(out)}（输出层无激活）")
    return out


def main():
    model = build()
    x = [Value(1.0), Value(2.0)]

    print("=" * 62)
    print("网络结构: MLP(2, [2, 1])")
    print("输入   x = [1.0, 2.0]")
    print("=" * 62)

    for li, layer in enumerate(model.layers):
        nin = len(layer.neurons[0].w)
        nout = len(layer.neurons)
        act = "ReLU" if layer.neurons[0].nonlin else "Linear"
        print(f"\n【Layer {li}】{nin} → {nout}   ({act})")

        outs = [explain(n, x, f"Neuron {k}") for k, n in enumerate(layer.neurons)]
        x = outs[0] if len(outs) == 1 else outs

        if isinstance(x, list):
            print(f"  -> 本层输出 h{li + 1} = "
                  f"[{', '.join(fmt(v) for v in x)}]")
        else:
            print(f"  -> 最终输出 y = {fmt(x)}")

    # 前向传播的同时已经建好了计算图，从输出节点出发即可遍历全图
    seen = set()
    stack = [x]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(v._prev)

    ops = {}
    for v in seen:
        key = v._op or "叶节点"
        ops[key] = ops.get(key, 0) + 1

    print("\n" + "=" * 62)
    print("前向的同时已在建图（这张图正是 backward 要反向遍历的对象）:")
    print(f"  从输出节点出发可达的 Value 节点总数 = {len(seen)}")
    print("  按运算类型统计: "
          + ", ".join(f"{k}×{v}" for k, v in sorted(ops.items())))
    print("=" * 62)


if __name__ == "__main__":
    main()
