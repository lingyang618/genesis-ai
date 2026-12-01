# Genesis — Birth of an AI

[日本語](README.md) · 中文 · [English](README_EN.md)


[打开交互演示](https://lingyang618.github.io/genesis-ai/) · v0.1.0

![Genesis — local training, measured learning curves and controlled experiments](docs/images/project-preview.jpg)

## WHY — 看见学习的发生

Genesis 是观察微型语言模型如何从随机权重逐步学会预测下一个字符的实验室。
它是教育与研究试验，不追求复现大型模型的能力。通过真实记录、可读代码和明确的
局限性，让训练过程可以检查。生成全部来自本地 PyTorch 模型，无外部 LLM API，
不使用模拟数据冒充训练结果。

## WHAT — 三种模型、三个种子

| 模型 | 参数量 | 可参考的输入 |
|---|---:|---|
| 可学习字符 Bigram | 4,225 | 当前一个字符 |
| 完整因果注意力 Transformer | 421,632 | 最多64个字符 |
| 局部因果注意力 Transformer | 421,632 | 每层8个，两层最大15个 |

Transformer 使用2层 pre-norm block、128维、4头、可学习位置嵌入、4倍宽 GELU MLP、
残差连接与不共享权重的输出投影。不使用 dropout 或学习率调度。词表仅在训练部分拟合，
共65个字符：适合观察文字形态的形成，但不利于高效学习长距离语义关系。

静态网站默认日语，支持中英日切换，包含初始阶段在内的每组9个检查点、固定提示词的
未编辑生成、下一字符概率、损失曲线与可选择层和头的注意力矩阵。共81阶段、162组
提示词观察。首页球体明确标注为原理示意，不是激活或训练数据。

## HOW — 复现与核验

实际环境为 Python 3.13.3、PyTorch 2.15.0。可复用已有环境，或在项目内新建虚拟环境。
无需前端依赖，也不依赖 NumPy。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m genesis.train --config configs/smoke-cpu.json --out runs/my-smoke
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

访问 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。只浏览现有展示时，仅需最后一条命令。
不要用 `file://` 直接打开，以免浏览器限制 JSON fetch。`docs/` 可直接用于 GitHub Pages，
没有构建步骤。代码采用MIT许可证，演示网站通过GitHub Pages提供。


### 最小流程与完整实验复现

上面的命令验证依赖、测试、30步 Smoke Test 与现有网站运行。完整实验复现另行执行
下列命令，在独立输出目录完成九组运行和81个检查点核验，不覆盖公开展示数据。

```sh
python -m genesis.experiment --device auto --root runs/reproduction
python -m genesis.export --root runs/reproduction --destination runs/reproduction-export
python -m genesis.verify --root runs/reproduction --site runs/reproduction-export
```

实验拒绝覆盖已有输出。重复实验使用新的 `--root`，并向 export 和 verify 传入相同值。
每组配置保存于 `configs/`。本地生成与断点恢复：

```sh
python -m genesis.generate runs/final/full-seed-42/step-001200.pt --prompt 'ROMEO:' --tokens 200 --device cpu
python -m genesis.train --config configs/full-seed-42.json --out runs/resumed-full-42 \
  --resume runs/final/full-seed-42/step-000600.pt
```

恢复要求原始配置（含设备）、语料与训练源码校验值一致。只加载可信检查点，使用
`weights_only=True`。检查点不进入 Git，因此全新克隆后需先训练，再执行依赖检查点的
生成、完整导出和核验。

### 预先声明的实验口径

- Tiny Shakespeare 共1,115,394字符，连续90/10划分：训练1,003,854，验证111,540。
  训练部分拟合词表，验证未知字符为0，窗口与预测目标均不跨分割边界。
- 种子17、42、123；每组1,200次更新 × batch 16 × context 64 = **1,228,800训练 token**。
  有放回采样，不能当作独立字符数量或 epoch 数量。
- 完整／局部模型匹配初始权重、批次序列、参数量与优化条件：AdamW LR 0.001、
  weight decay 0.01、gradient clip 1.0。窗口8含当前位置，两层最大范围为`1+2×(8−1)=15`。
- Bigram 使用零初始化、LR 0.03和相同 token 预算。它是不同容量的基础基准，
  不能把与 Transformer 的全部差距归因于注意力。
- 每个划分使用128个固定等距窗口 × 64个目标 = 8,192个目标字符评估。
  图上的训练损失也是固定窗口评估，不是某一次更新的批次损失。
- token 加权交叉熵单位为 nats/字符；BPC = loss / ln(2)，perplexity = exp(loss)。
  比较最后一步，不用验证损失早停或挑选最优检查点。验证不更新模型权重。
- step 0及每150步保存模型、optimizer、RNG和配置。两个固定提示词，生成96字符，
  温度0.8，采样种子2026/2027。展示的下一字符概率温度为1。
  注意力与概率由真实检查点权重在CPU重新计算。

完整核验会逐一对照81个检查点、162组观察、原始损失与生成记录，并在CPU重算最终损失。
单元测试确认CPU断点续训与连续训练逐位一致。MPS在沙箱外可用；初始不可用来自沙箱GPU
访问隔离，无需修改系统。不保证跨设备或库版本的MPS逐位复现。现有环境的PyTorch会发出
可选NumPy集成警告，本实现不使用`.numpy()`。

[原始记录](docs/data/raw/) · [汇总与校验值](docs/data/manifest.json) ·
[实验设计](docs/experiment.md) · [运行环境](docs/environment.md)

## SO WHAT — 观察与边界

最终验证损失，3个种子的均值 ± 样本SD，单位 nats/字符：

| 模型 | 验证损失 |
|---|---:|
| Bigram | 2.5053 ± 0.0016 |
| 完整 | 1.9057 ± 0.0073 |
| 局部 | 1.8714 ± 0.0096 |

局部−完整的配对差为−0.0199、−0.0340、−0.0488，均值−0.0343。
原假设关注更长上下文是否有帮助；本次短训练中，局部模型在三个种子上的损失均更低。
局部归纳偏置、优化难易可能是解释，但当前实验未分离原因。SD不是置信区间，也未做显著性检验。

最终源码九组实验总耗时**93.1秒**，包括初始化、评估、生成和保存。修复前的审查用实验
耗时118.3秒；30步 Smoke Test 的 CPU/MPS 流程分别约0.45秒和6.25秒。
最终比较仅使用最终源码实验，不从这些流程计时推断通用硬件或稀疏注意力的速度优势。

输出开始出现类似词语的结构，但拼写、语法与语义仍不稳定。仅单一作者、3个种子、小容量、
短训练和部分验证窗口；没有独立测试集。位置不重叠仍可能存在重复表达。
局部注意力采用密集矩阵遮罩，因此不检验稀疏实现的内存／速度优势。
注意力权重不等于完整推理解释，网站只支持两个已保存输入，不提供任意输入的在线推理。

### 来源、AI辅助与发布

项目代码使用MIT许可证。实现遵循[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
中的标准思想，使用[PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html)。
模型与训练代码针对本项目实现，没有复制整个现成项目。语料来自
[char-rnn / Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)。
上游README声明MIT，但没有单独的语料许可证文件。见[NOTICE](data/NOTICE.md)与
[来源及SHA-256](data/provenance.json)。

AI代理辅助了设计、实现、测试、文档、UI和独立代码审查，不声称纯人工独立开发或同行评审。
指标与生成文本均来自真实本地运行。虚拟环境、缓存与检查点已忽略。
项目由所有者批准以v0.1.0发布，保留代码与语料来源、许可及AI辅助说明。

[验证记录与未验证范围](docs/validation.md) · [移动端截图](docs/images/mobile.jpg)

独立干净环境的依赖安装、最小流程与完整九组实验均已验证。
[实测复现记录](docs/reproduction.json)：CPU全实验71.0秒，与原MPS组均值最大差1.27×10⁻⁶。

[公开环境验证记录](docs/publication.json) · [已部署网站截图](docs/images/published.jpg)
