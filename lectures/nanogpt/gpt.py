import torch
import torch.nn as nn
from torch.nn import functional as F

# =============================================================================
# 超参数（hyperparameters）
# =============================================================================
batch_size = 64   # 批大小：一次并行处理多少条独立的序列
block_size = 256  # 上下文长度：预测时最多能看到多少个 token（位置编码的最大长度）
max_iters = 5000  # 训练迭代总次数
eval_interval = 500  # 每隔多少步评估一次 train/val 损失
learning_rate = 3e-4  # 学习率
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 有 GPU 就用 GPU，否则用 CPU
eval_iters = 200  # 评估损失时采样多少个 batch 求平均（减少波动）
n_embd = 384    # 嵌入维度（每个 token 的向量长度）
n_head = 6      # 注意力头数
n_layer = 6     # Transformer 块的层数
dropout = 0.2   # dropout 比例（正则化，防止过拟合）
# ------------

torch.manual_seed(1337)  # 固定随机种子，保证结果可复现

# 数据下载提示（本文件不自动下载，需手动 wget 或用下方 input.txt）
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()  # 读入整个莎士比亚文本，作为训练语料

# 统计文本里所有出现过的唯一字符（字符级语言模型，不是词级）
chars = sorted(list(set(text)))
vocab_size = len(chars)  # 词表大小 = 唯一字符数
# 建立「字符 <-> 整数」双向映射
stoi = { ch:i for i,ch in enumerate(chars) }  # 字符 → 编号
itos = { i:ch for i,ch in enumerate(chars) }  # 编号 → 字符
encode = lambda s: [stoi[c] for c in s]  # 编码器：字符串 → 整数列表
decode = lambda l: ''.join([itos[i] for i in l])  # 解码器：整数列表 → 字符串

# 划分训练集 / 验证集
data = torch.tensor(encode(text), dtype=torch.long)  # 整个文本编码成一维长整型张量
n = int(0.9*len(data))  # 前 90% 作为训练集，剩余 10% 作为验证集
train_data = data[:n]
val_data = data[n:]

# -----------------------------------------------------------------------------
# 数据加载：每次随机抽一个 batch
# -----------------------------------------------------------------------------
def get_batch(split):
    # 生成一小批输入 x 和对应的目标 y
    data = train_data if split == 'train' else val_data  # 选择训练集或验证集
    ix = torch.randint(len(data) - block_size, (batch_size,))  # 随机抽 batch_size 个起始位置
    x = torch.stack([data[i:i+block_size] for i in ix])  # x：从起始位置开始的 block_size 个 token
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])  # y：x 整体右移一位（预测下一个 token）
    x, y = x.to(device), y.to(device)  # 搬到 GPU/CPU
    return x, y

@torch.no_grad()  # 评估阶段不计算梯度，节省显存
def estimate_loss():
    out = {}
    model.eval()  # 切到评估模式（关闭 dropout 等）
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()  # 取多个 batch 的平均，得到稳定的损失估计
    model.train()  # 切回训练模式
    return out

class Head(nn.Module):
    """ 单个自注意力头（one head of self-attention）

    自注意力核心思想：每个 token 都根据它与其他 token 的「相关性」，
    对其他 token 的 value 做加权求和，从而融合上下文信息。
    """

    def __init__(self, head_size):
        super().__init__()
        # 三个线性投影：把输入分别映射成 key / query / value
        # 维度都从 n_embd 压缩到 head_size（每个头的子空间）
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 下三角矩阵：用于因果掩码（causal mask），让每个 token 只能看到「过去」的 token
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 输入形状：(batch, time-step, channels) = (B, T, C)
        # 输出形状：(batch, time-step, head size) = (B, T, hs)
        B,T,C = x.shape
        k = self.key(x)    # (B, T, hs) —— key：被查询的信息
        q = self.query(x)  # (B, T, hs) —— query：发起查询的信息
        # 计算注意力分数（"affinities"，亲密度）：q 与 k 的点积，再除以 sqrt(head_size) 防止数值过大
        # (B, T, hs) @ (B, hs, T) -> (B, T, T)，wei[i, t1, t2] 表示「位置 t1 对位置 t2 的关注程度」
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, T)
        # 因果掩码：把上三角（未来位置）的分数置为 -inf，softmax 后变为 0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # 对每一行做 softmax，变成「注意力权重」且和为 1
        wei = self.dropout(wei)  # 随机丢弃部分注意力连接（正则化）
        # 用注意力权重对 value 做加权求和（信息聚合）
        v = self.value(x)  # (B, T, hs)
        out = wei @ v  # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ 多头注意力：并行运行多个自注意力头（multiple heads in parallel）

    为什么多头？不同头可以关注不同层面的关系（如语法、语义、位置等），
    让模型从多个子空间同时提取信息，表达力更强。
    """

    def __init__(self, num_heads, head_size):
        super().__init__()
        # 创建 num_heads 个独立的 Head
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # 把所有头的输出拼起来后，再投影回 n_embd 维
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 并行计算每个头，在最后一维（特征维）拼接
        # 每个头输出 (B, T, hs)，拼接后 (B, T, num_heads*hs)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))  # 投影回 n_embd 维
        return out

class FeedFoward(nn.Module):
    """ 前馈网络（Feed-Forward）：一个「扩展 → 激活 → 收缩」的两层线性结构

    作用：在注意力层完成「token 之间的信息交流」之后，
    这个前馈层对每个 token 独立地做非线性变换（计算/加工），
    先把维度扩到 4 倍再压缩回来，给模型更强的表达能力。
    """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # 扩展：n_embd → 4*n_embd
            nn.ReLU(),                       # 非线性激活
            nn.Linear(4 * n_embd, n_embd),   # 收缩：4*n_embd → n_embd
            nn.Dropout(dropout),             # 正则化
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer 块：一次「信息交流 + 信息加工」的完整循环

    结构（含残差连接 + LayerNorm）：
        x ──▶ LayerNorm ──▶ MultiHeadAttention ──▶ (+) ──▶ LayerNorm ──▶ FeedForward ──▶ (+) ──▶ 输出
        ▲                                        │    ▲                                        │
        └──────────── 残差连接（直接跳过）────────┘    └──────────── 残差连接（直接跳过）────────┘

    - LayerNorm：层归一化，稳定训练
    - 残差连接（x + ...）：让梯度能直接回传，缓解深层网络的梯度消失
    """

    def __init__(self, n_embd, n_head):
        # n_embd: 嵌入维度；n_head: 注意力头数
        super().__init__()
        head_size = n_embd // n_head  # 每个头的子空间维度 = 总维度 / 头数
        self.sa = MultiHeadAttention(n_head, head_size)  # 自注意力（信息交流）
        self.ffwd = FeedFoward(n_embd)  # 前馈网络（信息加工）
        self.ln1 = nn.LayerNorm(n_embd)  # 注意力前的层归一化
        self.ln2 = nn.LayerNorm(n_embd)  # 前馈前的层归一化

    def forward(self, x):
        # 注意顺序：先 LayerNorm，再子层，最后加残差（pre-norm 结构，GPT 标准做法）
        x = x + self.sa(self.ln1(x))   # 注意力 + 残差
        x = x + self.ffwd(self.ln2(x)) # 前馈 + 残差
        return x

class GPTLanguageModel(nn.Module):
    """ 完整 GPT 语言模型

    整体网络结构（前向传播数据流）：

        idx (B, T)  输入 token 编号
          │
          ├──▶ Token Embedding   (B, T, n_embd)     —— 每个 token 查表得到向量
          │
          └──▶ Position Embedding (T, n_embd)       —— 每个位置一个向量（记录位置信息）
                  │
                  ▼  相加
              (B, T, n_embd)
                  │
                  ▼
        ┌─────────────────────────┐
        │  Block × n_layer (6 层) │  ← 重复堆叠的 Transformer 块
        │  ┌───────────────────┐ │     （每层：LayerNorm → 注意力 → 残差 → LayerNorm → 前馈 → 残差）
        │  └───────────────────┘ │
        └─────────────────────────┘
                  │
                  ▼
        LayerNorm (最终层归一化)   (B, T, n_embd)
                  │
                  ▼
        lm_head (线性层)          (B, T, vocab_size) —— 每个位置预测下一个 token 的得分(logits)
    """

    def __init__(self):
        super().__init__()
        # Token 嵌入表：vocab_size 个 token，每个映射成 n_embd 维向量
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # 位置嵌入表：block_size 个位置，每个映射成 n_embd 维向量（让模型知道 token 的先后顺序）
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # 堆叠 n_layer 个 Transformer 块
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)  # 最终的层归一化
        self.lm_head = nn.Linear(n_embd, vocab_size)  # 输出层：映射到词表空间，得到每个 token 的 logits

        # 更好的初始化（原视频没讲，但对性能很重要，后续视频会补充）
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """ 参数初始化：线性层和嵌入层都用正态分布 N(0, 0.02) 初始化，偏置置零 """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # idx 和 targets 都是 (B, T) 的整数张量；targets 为 None 时只做推理（不计算损失）
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)  # token 嵌入 (B, T, C)，C = n_embd
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # 位置嵌入 (T, C)
        x = tok_emb + pos_emb  # 两者相加，融合「内容」和「位置」信息 (B, T, C)
        x = self.blocks(x)  # 通过所有 Transformer 块 (B, T, C)
        x = self.ln_f(x)  # 最终层归一化 (B, T, C)
        logits = self.lm_head(x)  # 映射到词表空间 (B, T, vocab_size)

        if targets is None:
            loss = None  # 推理阶段：无损失
        else:
            # 训练阶段：计算交叉熵损失
            # 注意：logits 形状也是 (B, T, vocab_size)，这里重新取一次 shape 避免和上面的 B, T 混淆
            _, _, vocab = logits.shape
            logits = logits.view(-1, vocab)   # 展平成 (B*T, vocab_size)，每个 token 一行
            targets = targets.view(-1)        # 展平成 (B*T,)，每个 token 一个目标
            loss = F.cross_entropy(logits, targets)  # 交叉熵损失（自动做 softmax）

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """ 自回归生成：逐个采样下一个 token，直到生成 max_new_tokens 个新 token """
        # idx 是 (B, T)，当前上下文的 token 编号
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]  # 只保留最后 block_size 个 token（超出上下文长度就截断）
            logits, loss = self(idx_cond)  # 前向得到 logits
            logits = logits[:, -1, :]  # 只取最后一个时间步的 logits，形状 (B, C)
            probs = F.softmax(logits, dim=-1)  # softmax 转成概率分布 (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # 按概率采样下一个 token (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # 把采样结果拼到序列末尾 (B, T+1)
        return idx

# =============================================================================
# 训练主流程
# =============================================================================
model = GPTLanguageModel()  # 实例化模型
m = model.to(device)  # 搬到 GPU/CPU
# 打印模型参数量（单位：百万）
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# 创建优化器：AdamW（Adam + 权重衰减，现代训练常用优化器）
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # 每隔 eval_interval 步（以及最后一步）评估一次 train/val 损失，观察是否过拟合
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 抽一个训练 batch
    xb, yb = get_batch('train')

    # 标准训练三步：前向 → 反向 → 更新参数
    logits, loss = model(xb, yb)  # 前向传播，计算损失
    optimizer.zero_grad(set_to_none=True)  # 清空上一步的梯度（set_to_none=True 更省显存）
    loss.backward()  # 反向传播，计算梯度
    optimizer.step()  # 更新参数

# =============================================================================
# 生成文本
# =============================================================================
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # 起始上下文：一个「换行符」token（编号 0）
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))  # 生成 500 个新 token 并解码打印
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))  # 可选的：生成更长文本写文件
