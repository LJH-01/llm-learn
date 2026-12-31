"""
inspect_fineweb.py - 查看 HuggingFaceFW/fineweb-edu 数据集的前若干条数据
=======================================================================

用途：
    快速查看 FineWeb-Edu 数据集中每条记录长什么样（字段 + 正文预览）。

用法：
    python inspect_fineweb.py          # 默认查看 sample-10BT 的前 10 条
    python inspect_fineweb.py 20       # 查看前 20 条

说明：
    使用 streaming=True 流式加载，只会下载极少量数据，
    不需要先把整个数据集（约 28.5GB）下载到本地。
"""

import sys

from datasets import load_dataset

# 保证中文在 Windows 控制台正常输出（默认编码可能是 GBK，会乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ============================= 配置 =============================
DATASET_NAME = "HuggingFaceFW/fineweb-edu"   # 数据集
CONFIG_NAME = "sample-10BT"                  # 子集（采样 100 亿 token）
SPLIT = "train"                              # 划分：train / val
DEFAULT_N = 10                               # 默认查看多少条
TEXT_PREVIEW_LEN = 300                       # 每条正文预览多少字符

# 需要展示的字段（按顺序打印；不存在的字段显示 <无>）
SHOW_FIELDS = [
    "id",
    "dump",
    "url",
    "language",
    "language_score",
    "token_count",
    "score",
    "int_score",
]

# =========================== 主逻辑 =============================


def main():
    # 允许用命令行参数指定条数：python inspect_fineweb.py 20
    n = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N

    # streaming=True：流式加载，只拉取需要的少量数据
    ds = load_dataset(DATASET_NAME, name=CONFIG_NAME, split=SPLIT, streaming=True)

    print("=" * 80)
    print(f"数据集: {DATASET_NAME}")
    print(f"子集  : {CONFIG_NAME}    划分: {SPLIT}")
    print(f"显示前 {n} 条")
    print("=" * 80)

    shown = 0
    for i, ex in enumerate(ds):
        if i >= n:
            break
        shown += 1

        print(f"\n【第 {i} 条】")
        # 1) 打印普通字段
        for key in SHOW_FIELDS:
            print(f"  {key:<15}= {ex.get(key, '<无>')}")

        # 2) 打印正文（长度 + 预览）
        text = ex.get("text", "")
        print(f"  {'text_len':<15}= {len(text)} 字符")
        preview = text[:TEXT_PREVIEW_LEN].replace("\n", "\\n")
        suffix = " ..." if len(text) > TEXT_PREVIEW_LEN else ""
        print(f"  {'text':<15}= {preview}{suffix}")

    print("\n" + "=" * 80)
    print(f"完成，共显示 {shown} 条。")


if __name__ == "__main__":
    main()
