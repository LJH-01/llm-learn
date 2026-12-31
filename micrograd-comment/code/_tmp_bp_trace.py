"""临时脚本：逐节点追踪 test_mlp 的反向传播，打印每一步的梯度计算。"""
import sys, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'micrograd'))

from engine import Value
from nn import MLP

random.seed(42)
model = MLP(2, [8, 4, 1])

print('=== 参数初始值 ===')
for li, layer in enumerate(model.layers):
    for ni, n in enumerate(layer.neurons):
        print(f'L{li}N{ni}: w={[round(w.data, 8) for w in n.w]} b={round(n.b.data, 8)}')

x = [1.0, 2.0]
y_true = Value(1.0)

# ---- 手工 forward，记录每个神经元内部节点 ----
cur = x
layer_acts, layer_outs = [], []
for layer in model.layers:
    acts, outs = [], []
    for n in layer.neurons:
        a = sum((wi * xi for wi, xi in zip(n.w, x if not layer_acts else cur)), n.b)
        o = a.relu() if n.nonlin else a
        acts.append(a)
        outs.append(o)
    layer_acts.append(acts)
    layer_outs.append(outs)
    cur = outs

y_pred = layer_outs[-1][0]
base = y_pred - y_true
loss = base ** 2
print(f'\ny_pred={y_pred.data!r} base={base.data!r} loss={loss.data!r}')

# ---- 复刻 backward 的拓扑排序 + 逆序执行，边执行边打印 ----
topo, visited = [], set()


def build_topo(v):
    if v not in visited:
        visited.add(v)
        for c in v._prev:
            build_topo(c)
        topo.append(v)


build_topo(loss)
print(f'拓扑列表长度 = {len(topo)}，其中参数节点 65 个')

loss.grad = 1
for i, v in enumerate(reversed(topo)):
    before = [(round(c.data, 6), round(c.grad, 8)) for c in v._prev]
    v._backward()
    after = [(round(c.data, 6), round(c.grad, 8)) for c in v._prev]
    # 只打印真正传递了梯度、或梯度非零的节点，避免 100+ 行噪声
    if v.grad != 0:
        print(f'{i:3d} op={v._op or "leaf":5s} data={v.data: .8f} grad={v.grad: .8f} '
              f'-> children {before} => {after}')

print('\n=== 非零梯度参数：验算 grad = 输入 × 上游梯度 ===')
for li, layer in enumerate(model.layers):
    for ni, n in enumerate(layer.neurons):
        if n.b.grad != 0:
            up = n.b.grad
            if n.nonlin:
                print(f'L{li}N{ni} ReLU: act={layer_acts[li][ni].data: .8f} '
                      f'out={layer_outs[li][ni].data: .8f} act.grad={layer_acts[li][ni].grad: .8f} '
                      f'b.grad={n.b.grad: .8f}')
            for wi, w in enumerate(n.w):
                if w.grad != 0:
                    inp = (layer_outs[li - 1][wi].data if li > 0 else x[wi])
                    print(f'   w{wi}: grad={w.grad: .8f}  == 输入({inp: .8f}) × 上游({up: .8f}) '
                          f'= {inp * up: .8f}  check={abs(w.grad - inp * up) < 1e-12}')
