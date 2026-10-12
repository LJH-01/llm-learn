# 从零构建 nanoGPT

本仓库是从零复现 [nanoGPT](https://github.com/karpathy/nanoGPT/tree/master) 的项目。其中的 git 提交被特意保持为一步一步、干净清晰，以便你能轻松浏览提交历史，看到它是如何被逐步构建起来的。此外，还有一个配套的 [YouTube 视频讲座](https://youtu.be/l8pRSuU81PU)，在那里你可以看到我逐个介绍每个提交，并解释其中的各个部分。

我们基本上是从一个空文件开始，一步步复现出 [GPT-2](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（124M）模型。如果你有更多耐心或预算，这份代码也能复现 [GPT-3](https://arxiv.org/pdf/2005.14165) 模型。虽然 GPT-2（124M）模型在当年（2019 年，约 5 年前）可能训练了相当长的时间，但如今复现它只需约 1 小时、约 10 美元。如果你算力不够，需要一个云端 GPU 机器，为此我推荐 [Lambda](https://lambdalabs.com)。

请注意，GPT-2 和 GPT-3 都是简单的语言模型，在互联网文档上训练，它们所做的全部事情就是"梦呓"互联网文档。因此，本仓库/视频并不涉及对话（Chat）微调，你不能像和 ChatGPT 对话那样与它交谈。微调过程（虽然概念上很简单——SFT 无非是换掉数据集并继续训练）发生在本部分之后，将在稍后介绍。目前，以下是 124M 模型在训练 10B tokens 后，用 `"Hello, I'm a language model,"` 提示它时所生成的内容：

```
Hello, I'm a language model, and my goal is to make English as easy and fun as possible for everyone, and to find out the different grammar rules
Hello, I'm a language model, so the next time I go, I'll just say, I like this stuff.
Hello, I'm a language model, and the question is, what should I do if I want to be a teacher?
Hello, I'm a language model, and I'm an English person. In languages, "speak" is really speaking. Because for most people, there's
```

而在训练 40B tokens 之后：

```
Hello, I'm a language model, a model of computer science, and it's a way (in mathematics) to program computer programs to do things like write
Hello, I'm a language model, not a human. This means that I believe in my language model, as I have no experience with it yet.
Hello, I'm a language model, but I'm talking about data. You've got to create an array of data: you've got to create that.
Hello, I'm a language model, and all of this is about modeling and learning Python. I'm very good in syntax, however I struggle with Python due
```

哈哈。总之，等视频出来后，这里也会成为 FAQ 的园地，以及修复和勘误的地方——我相信这类内容会有不少 :)

关于讨论和提问，请使用 [Discussions 标签页](https://github.com/karpathy/build-nanogpt/discussions)；如需更快速的交流，可以看看我的 [Zero To Hero Discord](https://discord.gg/3zy8kqD9Cp)，频道 **#nanoGPT**：

[![](https://dcbadge.vercel.app/api/server/3zy8kqD9Cp?compact=true&style=flat)](https://discord.gg/3zy8kqD9Cp)

## 视频

[《让我们复现 GPT-2 (124M)》YouTube 讲座](https://youtu.be/l8pRSuU81PU)

## 勘误

- 小的清理：当我们切换到 flash attention 之后，忘记删除偏置的 `register_buffer`，已由最近的一个 PR 修复。
- 较早版本的 PyTorch 可能难以从 uint16 转换到 long。在 `load_tokens` 中，我们添加了 `npt = npt.astype(np.int32)`，即先用 numpy 把 uint16 转成 int32，再转成 torch 张量，最后转成 long。
- `torch.autocast` 函数接受一个 `device_type` 参数，我一直固执地想直接传 `device`，希望它能正常工作，但 PyTorch 实际上只想要类型本身，在某些 PyTorch 版本中会报错。所以我们希望把诸如 `cuda:3` 这样的设备去掉后缀、变成 `cuda`。目前，`mps`（Apple Silicon）设备会被归为 `device_type` 为 CPU，我不太确定这是否是 PyTorch 的预期做法。
- 令人困惑的是，`model.require_backward_grad_sync` 实际上在前向和后向传播中都会被使用。已将其设置上移，使其也能作用于前向传播。

## 生产环境

对于与 nanoGPT 非常相似、更接近生产级别的训练，我推荐查看以下仓库：

- [litGPT](https://github.com/Lightning-AI/litgpt)
- [TinyLlama](https://github.com/jzhang38/TinyLlama)

## 常见问题（FAQ）

## 许可证

MIT
