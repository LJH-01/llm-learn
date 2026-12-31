"""临时脚本：验证拓扑逆序的必要性——正序执行会怎样。"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'micrograd'))

from engine import Value
from nn import MLP

VALS = [1.0, 1.0, 0.5, -1.0, 0.5, -1.0, 2.0, 1.0, 0.0, 0.5, 0.0]


def build():
    model = MLP(2, [2, 1, 1])
    for layer in model.layers:
        for n in layer.neurons:
            n.nonlin = False
    for p, v in zip(model.parameters(), VALS):
        p.data = float(v)
    cur = [1.0, 2.0]
    for layer in model.layers:          # 绕过 Layer.__call__ 的单神经元返回 Value
        cur = [n(cur) for n in layer.neurons]
    loss = (cur[0] - Value(1.0)) ** 2
    return model, loss


def topo_of(v):
    topo, visited = [], set()

    def go(x):
        if x not in visited:
            visited.add(x)
            for c in x._prev:
                go(c)
            topo.append(x)

    go(v)
    return topo


# --- 正确：逆序 ---
model, loss = build()
topo = topo_of(loss)
loss.grad = 1
for v in reversed(topo):
    v._backward()
print('【逆序 reversed(topo)】loss =', loss.data)
for li, layer in enumerate(model.layers):
    for ni, n in enumerate(layer.neurons):
        print(f'  L{li}N{ni} w.grad={[round(w.grad,3) for w in n.w]} b.grad={round(n.b.grad,3)}')
print('  非零梯度 =', sum(1 for p in model.parameters() if p.grad != 0), '/ 11')

# --- 错误：正序 ---
model, loss = build()
topo = topo_of(loss)
loss.grad = 1
for v in topo:
    v._backward()
print('\n【正序 topo（从叶子到根）】loss =', loss.data)
for li, layer in enumerate(model.layers):
    for ni, n in enumerate(layer.neurons):
        print(f'  L{li}N{ni} w.grad={[round(w.grad,3) for w in n.w]} b.grad={round(n.b.grad,3)}')
print('  非零梯度 =', sum(1 for p in model.parameters() if p.grad != 0), '/ 11')

# --- 若 loss.grad 忘记置 1 ---
model, loss = build()
topo = topo_of(loss)
for v in reversed(topo):
    v._backward()
print('\n【逆序但忘记 loss.grad=1】')
print('  非零梯度 =', sum(1 for p in model.parameters() if p.grad != 0), '/ 11')
