"""
hellaswag.py - HellaSwag 数据集下载与评估脚本
============================================

HellaSwag 是一个用于评估语言模型 commonsense reasoning 能力的基准数据集。
https://github.com/rowanz/hellaswag

数据集结构：
- 每个样本提供一个上下文（context）和 4 个候选结尾（endings）
- 其中只有 1 个结尾是正确的
- 模型需要选出最合理的结尾

评估方式：
- 计算每个候选结尾的条件概率/损失
- 选择损失最低的结尾作为预测结果

支持的指标：
- acc：标准准确率（基于原始损失）
- acc_norm：标准化准确率（基于归一化后的概率）

数据集统计：
- 验证集：10,042 个样本
- 训练集：39,905 个样本
- 测试集：10,042 个样本

GPT-2 性能参考：
- gpt2 (124M): acc ≈ 28.92%, acc_norm ≈ 31.14%
- gpt2-xl (1558M): acc ≈ 40.04%, acc_norm ≈ 50.89%

使用方法：
    # 评估预训练模型
    python hellaswag.py -m gpt2 -d cuda

    # 或在训练脚本中调用
    from hellaswag import iterate_examples, render_example
"""

import sys
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F
from datasets import load_dataset
from transformers import GPT2LMHeadModel

# 保证中文在 Windows 控制台正常输出（默认编码可能是 GBK，会乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# =============================================================================
# 常量
# =============================================================================

# HellaSwag 数据集（Hugging Face 上的同名数据集）
# 说明：原版从 GitHub raw 下载 jsonl（https://raw.githubusercontent.com/rowanz/hellaswag），
#       但该地址在部分网络下返回 404/451 无法访问；这里改为从 Hugging Face 流式加载，
#       字段完全一致（ind / activity_label / ctx / endings / label / ...）。
HF_DATASET = "Rowan/hellaswag"

# 原始 split 名 → Hugging Face 的 split 名
SPLIT_MAP = {"train": "train", "val": "validation", "test": "test"}

# 初始化 GPT-2 tokenizer（用于编码文本）
enc = tiktoken.get_encoding("gpt2")


# =============================================================================
# 数据渲染（将 JSON 转换为 tensors）
# =============================================================================

def render_example(example):
    """
    将 HellaSwag 样本渲染为 PyTorch 张量

    每个样本包含：
    - ctx: 上下文（一个句子或段落）
    - endings: 4 个候选结尾
    - label: 正确答案的索引 (0, 1, 2, 或 3)

    返回：
    - data: 包含元数据的字典
    - tokens: shape = (4, max_len)，4 个候选的 token 序列（padding 到相同长度）
    - mask: shape = (4, max_len)，1 表示该位置属于候选结尾（用于计算损失）
    - label: 正确答案的索引

    重要：mask 的作用是只计算候选结尾部分的损失，
    不考虑上下文部分，因为不同候选结尾的上下文是相同的。
    """
    ctx = example["ctx"]           # 上下文
    label = int(example["label"])  # 正确答案索引（HF 版可能存成字符串，统一转 int）
    endings = example["endings"]   # 4 个候选结尾

    # 用于重现此评估的数据
    data = {
        "label": label,
        "ctx_tokens": None,
        "ending_tokens": [],
    }

    # 编码上下文
    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens

    # 编码每个候选结尾，并收集 tokens 和 mask
    tok_rows = []      # 4 个候选的完整 token 序列
    mask_rows = []     # 4 个候选的 mask（1 表示候选结尾部分）

    for end in endings:
        # 注意：GPT-2 tokenizer 需要在结尾前添加空格
        end_tokens = enc.encode(" " + end)

        # 完整序列 = 上下文 tokens + 结尾 tokens
        tok_rows.append(ctx_tokens + end_tokens)

        # mask: 上下文部分为 0，结尾部分为 1
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))

        data["ending_tokens"].append(end_tokens)

    # 处理不同候选结尾长度不一致的问题（padding 到相同长度）
    max_len = max(len(row) for row in tok_rows)

    # 创建 padded tensors
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)

    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, :len(tok_row)] = torch.tensor(tok_row)
        mask[i, :len(mask_row)] = torch.tensor(mask_row)

    return data, tokens, mask, label


def iterate_examples(split):
    """
    迭代指定分割的所有 HellaSwag 样本（从 Hugging Face 流式加载）

    参数:
        split: 'train', 'val', 或 'test'

    生成器：
        yield example: 每个样本（字典格式）
    """
    hf_split = SPLIT_MAP[split]
    ds = load_dataset(HF_DATASET, split=hf_split, streaming=True)
    for example in ds:
        yield example


# =============================================================================
# 评估函数
# =============================================================================

@torch.no_grad()
def evaluate(model_type, device, limit=None):
    """
    评估预训练模型在 HellaSwag 上的性能

    参数:
        model_type: Hugging Face 模型名称（如 'gpt2', 'gpt2-medium' 等）
        device: 设备（如 'cuda', 'cpu'）
        limit: 只评估前 N 条样本（None 表示全部 10042 条），用于快速试跑
    """
    # 没有 CUDA 时自动退回到 CPU，避免直接报错
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[提示] 未检测到 CUDA，自动改用 CPU（原设定: {device}）")
        device = "cpu"

    # 设置矩阵乘法精度（使用 tf32 可加速）
    torch.set_float32_matmul_precision('high')

    # 加载预训练模型
    model = GPT2LMHeadModel.from_pretrained(model_type)
    model.to(device)

    # 可选：使用 torch.compile 加速
    # model = torch.compile(model)

    num_correct_norm = 0  # 标准化正确数
    num_correct = 0       # 标准正确数
    num_total = 0          # 总数

    for example in iterate_examples("val"):
        # 到达限制条数就停止（快速试跑用）
        if limit is not None and num_total >= limit:
            break

        # 渲染样本为 tensors
        data, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)

        # 获取模型 logits
        logits = model(tokens).logits

        # 计算移位损失（预测下一个 token）
        shift_logits = (logits[..., :-1, :]).contiguous()
        shift_tokens = (tokens[..., 1:]).contiguous()

        # 展平
        flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_shift_tokens = shift_tokens.view(-1)

        # 计算每个位置的损失
        shift_losses = F.cross_entropy(
            flat_shift_logits,
            flat_shift_tokens,
            reduction='none'
        )
        shift_losses = shift_losses.view(tokens.size(0), -1)

        # 只对候选结尾部分计算平均损失
        shift_mask = (mask[..., 1:]).contiguous()
        masked_shift_losses = shift_losses * shift_mask

        # 求和并平均
        sum_loss = masked_shift_losses.sum(dim=1)
        avg_loss = sum_loss / shift_mask.sum(dim=1)

        # 找出损失最低的候选
        pred = sum_loss.argmin().item()
        pred_norm = avg_loss.argmin().item()

        # 累积统计
        num_total += 1
        num_correct += int(pred == label)
        num_correct_norm += int(pred_norm == label)

        print(f"{num_total} acc_norm: {num_correct_norm}/{num_total}={num_correct_norm/num_total:.4f}")

        # 调试：打印前几个样本的详细信息
        if num_total < 10:
            print("---")
            print(f"Context:\n {example['ctx']}")
            print(f"Endings:")
            for i, end in enumerate(example["endings"]):
                print(f"{i} (loss: {avg_loss[i].item():.4f}) {end}")
            print(f"predicted: {pred_norm}, actual: {label}")

    # 最终汇总
    print("\n" + "=" * 60)
    print(f"评估完成：共 {num_total} 条样本")
    print(f"  acc      = {num_correct}/{num_total} = {num_correct / num_total:.4f}")
    print(f"  acc_norm = {num_correct_norm}/{num_total} = {num_correct_norm / num_total:.4f}")


# =============================================================================
# 命令行接口
# =============================================================================

def print_examples(n):
    """打印前 n 条真实样本（用于查看数据格式）"""
    for i, example in enumerate(iterate_examples("val")):
        if i >= n:
            break
        print(f"\n===== 样本 {i} =====")
        print(f"  ind            : {example.get('ind')}")
        print(f"  activity_label : {example.get('activity_label')}")
        print(f"  ctx            : {example.get('ctx')}")
        label = int(example.get("label"))   # 统一转 int，避免与循环变量 j 类型不一致
        print("  endings        :")
        for j, end in enumerate(example.get("endings", [])):
            mark = "   <== 正确答案" if j == label else ""
            print(f"    [{j}] {end}{mark}")
        print(f"  label          : {label}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HellaSwag 数据查看 / 评估脚本")
    parser.add_argument(
        "-m", "--model_type",
        type=str,
        default="gpt2",
        help="模型类型（如 gpt2, gpt2-medium, gpt2-large, gpt2-xl）"
    )
    parser.add_argument(
        "-d", "--device",
        type=str,
        default="cpu",
        help="设备（如 cuda, cpu）"
    )
    parser.add_argument(
        "--show",
        type=int,
        default=6,
        help="只打印前 N 条真实样本，例如 --show 6",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="运行 HellaSwag 评估",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只评估前 N 条样本（快速试跑），例如 --limit 50",
    )
    args = parser.parse_args()

    # 行为说明：
    #   1) 带 --show N                     → 打印 N 条真实样本后退出
    #   2) 带 --eval / -m / -d / --limit   → 运行评估
    #   3) 完全不带任何参数                 → 默认打印 6 条样本
    if args.show is not None:
        print_examples(args.show)
    if args.eval or args.limit is not None:
        evaluate(args.model_type, args.device, limit=args.limit)



# =============================================================================
# 数据格式说明
# =============================================================================
#
# HellaSwag JSON item 示例：
# {
#     "ind": 24,
#     "activity_label": "Roof shingle removal",
#     "ctx_a": "A man is sitting on a roof.",
#     "ctx_b": "he",
#     "ctx": "A man is sitting on a roof. he",
#     "split": "val",
#     "split_type": "indomain",
#     "label": 3,
#     "endings": [
#         "is using wrap to wrap a pair of skis.",
#         "is ripping level tiles off.",
#         "is holding a rubik's cube.",
#         "starts pulling up roofing on a roof."
#     ],
#     "source_id": "activitynet~v_-JhWjGDPHMY"
# }
#
# 字段说明：
# - ind: 数据集 ID
# - activity_label: ActivityNet 或 WikiHow 标签
# - ctx_a: 上下文（上半部分，可能是完整的句子）
# - ctx_b: 上下文（下半部分，不完整的短语）
# - ctx: 完整的上下文 = ctx_a + " " + ctx_b
# - endings: 4 个候选结尾
# - label: 正确答案的索引 (0-3)
# - split: train, val, 或 test
# - split_type: indomain（训练时见过类似活动）或 zeroshot（未见过的活动）
# - source_id: 来源视频或 WikiHow 文章 ID
#