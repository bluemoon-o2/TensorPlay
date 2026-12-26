# TensorPlay 核心框架与 Mega 生态技术白皮书（v1.5.0a0）

本目录包含 **TensorPlay 核心框架与 Mega 生态技术白皮书**的完整 LaTeX 源码、统一色板矢量图表与编译产物 [`main.pdf`](main.pdf)。全书按业界旗舰技术白皮书体例编排：极简封面（p.1）、三段式克制摘要与读者导引（p.2）、单页紧凑目录（p.3），**第 4 页直接进入第 1 章正文**；正文收束为 8 个纵深主章，每章新页起章并配动态章名页眉，全书原位补齐 14 篇学术/工程文献引用，源码导航、复现命令与双栏缩略语/术语表统一归档于书末附录 A--B。

## 目录结构（8 大主章 + 参考文献 + 附录 A--B）

```text
docs/whitepaper/
├── main.tex                                         # 封面、摘要、单页目录、统一色板与主控模板
├── main.pdf                                         # 最新编译产物（本地构建，不入 Git）
├── sections/
│   ├── 01-architecture-overview.tex                 # 第 1 章：背景、设计约束与全栈体系结构
│   ├── 02-core-runtime-autograd.tex                 # 第 2 章：TensorPlay 核引擎（P10、128 位分发、C11 ABI、TPX）
│   ├── 03-compiler-stax-deployment.tex              # 第 3 章：全栈编译与云端同源部署（GraphCore、Stax Gen-3、.play v2、TRT）
│   ├── 04-llm-vmm-quantization.tex                  # 第 4 章：前沿大模型原语、VMM 显存服务与全链路低比特量化
│   ├── 05-distributed-megatrain.tex                 # 第 5 章：5D 分布式并行与 megaTrain 大规模训练引擎
│   ├── 06-megainfer-serving.tex                     # 第 6 章：MegaInfer：配置优先 Day-0 高吞吐推理服务引擎
│   ├── 07-megarl-posttraining.tex                   # 第 7 章：megaRL：异步强化学习后训练与高效增量权重同步
│   ├── 08-heterogeneous-benchmarks-governance.tex   # 第 8 章：异构算力、领域生态、全栈实测与工程治理
│   ├── 09-appendix-engineering.tex                  # 附录 A：全栈源码导航地图、环境变量与开发者复现清单
│   └── 10-appendix-glossary.tex                     # 附录 B：双栏缩略语速查与分层核心架构术语表
└── figures/
    ├── cover_preview.png                            # 由最新 main.pdf 第 1 页生成的极简封面预览
    ├── mega-ecosystem-zh.pdf                        # TensorPlay 1.5.0 与 Mega 生态分层图
    ├── 10-block-mask.png                            # flex_attention 块稀疏掩码压缩图
    ├── config-first-day0-zh.pdf                     # Manifest-First Day-0 单一事实来源契约图
    ├── megainfer-vs-vllm-zh.png                     # MegaInfer vs vLLM 0.35.0 Decode 吞吐图
    └── chart_*.pdf                                  # 6 张同色板矢量实测图（megaTrain / 瀑布 / megaRL / 编译 / Gen-3 / MetaX）
```

## 本地编译（TeX Live 2024/2026）

仅需两轮 `xelatex`（无需 `makeglossaries`）：

```bash
cd docs/whitepaper
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

依赖宏包：`ctex`（默认使用 `Noto Serif/Sans/Mono CJK SC` 完整覆盖包括“昇”在内的 CJK 字符）、`tikz`、`tcolorbox`、`listings`、`booktabs`、`tabularx`、`titletoc`、`multicol`、`needspace`。

## 质量门禁

- **红线与品牌核查**：0 处 `AGENTS.md` 禁用词、0 处中英文品牌名混拼、0 处 AI 腔调套话。
- **可读性与学术溯源**：正文第 1--8 章 0 `path:line`、0 代码块、14/14 参考文献正文原位引用。
- **版面逐页核验**：正文第 4 页起读、单页目录、0 错误/0 缺字/0 Overfull、0 单字孤寡行与孤立空白大图页。
