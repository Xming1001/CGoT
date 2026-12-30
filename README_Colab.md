# CGoT · BiLayer-R1 完整迁移包

[打开 Colab 直接运行](https://colab.research.google.com/github/Xming1001/CGoT/blob/colab-20261230/CGoT_Colab.ipynb) · [GitHub Release](https://github.com/Xming1001/CGoT/releases/tag/colab-20261230)

## 在 Colab 上运行

选择 GPU 运行时，点击「运行时 → 全部运行」。笔记本从公开 Release 下载 13 个分卷，依次校验并自动合并。无需 GitHub、Hugging Face 令牌或 Google Drive。若链接无法打开，可下载 Release 的 [CGoT_Colab.ipynb](https://github.com/Xming1001/CGoT/releases/download/colab-20261230/CGoT_Colab.ipynb)，在 Colab 选择「文件 → 打开笔记本 → 上传」。

建议至少预留 19 GiB 本地可用磁盘。下载中断后，在同一运行时重新运行第 1 步即可复用已验证的分卷。普通 GPU 默认进行数据预检和一题推理。无 GPU 时，脚本抽取前 256 条有效事实验证 E5 和 FAISS，并跳过 Qwen 生成。运行时没有持久化保证，如要保留轨迹，可勾选笔记本中的保存选项。

## 在本地下载一个完整 ZIP

先下载 [download_cgot.py](https://github.com/Xming1001/CGoT/releases/download/colab-20261230/download_cgot.py)。在存放这个文件的目录执行以下命令，使用 Python 3.10 或更高版本，无需安装额外依赖。

```bash
python3 download_cgot.py
```

另一个办法是从 Release 下载所有以 `.zip.001` 起连续编号的 13 个分卷，放在同一目录，用 7-Zip 打开第一个分卷，或在 Linux 执行以下命令。校验文件也在 Release 中。

```bash
cat CGoT-Colab-20261230.zip.[0-9][0-9][0-9] > CGoT-Colab-20261230.zip
sha256sum --check CGoT-Colab-20261230.zip.sha256
```

完整 ZIP 的 SHA-256 为 `04584303c4e411604c270fd68c466f2706e4a924efcca87e795308b0d2f3edb6`。ZIP 内附的笔记本支持从 Drive 或本地解压，直接从 GitHub 运行请使用 Release 页面单独列出的笔记本。系统自动生成的 Source code 压缩包只含 Git 仓库内容。

## 包内数据

- 源码基于提交 `4afb99e2510fd7e5c2140e5803942c49f62cd8db`。原版 `bilayer_b200.tar.gz` 和独立校验文件已经在 ZIP 内。只需要原版迁移包的使用者也可从本 Release 单独下载这两项。
- Qwen3-4B-Instruct-2507 基座共 3 个权重分片，E5 使用 `e5-base-v2`。推理附带 6 个 Python 安装包，复用运行时已有的 PyTorch 和 NumPy。没有提供训练后检查点。
- SFT 标准版与精简版各 1,756 条，使用相同轨迹。MultiTQ 为 805 条，CRON 为 951 条。
- MultiTQ 的两个 GRPO 题池有 102,700 和 385,292 行，CRON 有 11,995 和 14,838 行。两阶段存在重复题。CRON 另附 160 条拒答候选。
- 包含完整 MultiTQ、CRON 与 ICEWS Actor 图谱。对应测试集分别为 54,584、8,344、14,621 题，共 77,549 题。ICEWS 只用于跨域测试。
- 保留本版 B200 独立全参 SFT、v4/v5 双奖励 GRPO 和三套评测入口。默认每个 GRPO 任务为 500 步，每步 16 题，每题 8 条轨迹。训练请使用原版 `bilayer_b200/README.md` 中的 B200 环境与运行命令。

本包用于复现实验。模型、数据集与第三方代码沿用各自的许可和使用条件。

