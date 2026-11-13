# 在各自私有目录运行参考评测

本入口针对官方 ProGAN 预训练 UFD。无需访问其他同学目录，不要求大家使用相同账号或相同绝对路径。历史全量结果在 `reports/official_pretrained_20261113/`；整理后的代码应先完成小测试再用于新运行。

## 环境与目录

在仓库根目录，激活自己的 Python 3.10+ 环境。GPU/CUDA 依赖与历史实验一致时可安装：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-eval.txt
```

如集群统一提供其他匹配版本，应记录实际环境并重新检查数值，不假定完全等价。增强模块仍可单独按 `augmentation/requirements.txt` 使用，不必安装 PyTorch。

默认工作目录为仓库根目录，也可以在当前账号拥有权限的位置创建独立目录：

```bash
export EVAL_WORKSPACE="$HOME/ufd_eval_workspace"
mkdir -p "$EVAL_WORKSPACE"
export EVAL_PYTHON="$(command -v python)"
export EVAL_RUN_ID=official_pretrained_01
```

以上 `$HOME` 由各同学自己的 shell 解释，不是某个账号路径。也可以把 `EVAL_WORKSPACE` 指向自己有写权限的项目存储；运行代码不预设目录必须等于用户名。

配置文件为 `configs/pretrained_val.json`。相对资产路径相对于工作目录解析，默认：

```text
<workspace>/data/genimage_test.zip
<workspace>/manifests/val.jsonl
<workspace>/weights/fc_weights.pth
<workspace>/weights/clip/ViT-L-14.pt
<workspace>/external/UniversalFakeDetect
<workspace>/runs/<run-name>/{smoke,full}
```

UFD 源码每人自行获取，例如：

```bash
mkdir -p "$EVAL_WORKSPACE/external"
git clone https://github.com/Yuheng-Li/UniversalFakeDetect "$EVAL_WORKSPACE/external/UniversalFakeDetect"
export UFD_ROOT="$EVAL_WORKSPACE/external/UniversalFakeDetect"
```

若已有自己的 UFD 源码，直接设置 `UFD_ROOT`。历史使用的上游提交在 `reports/official_pretrained_20261113/model_provenance.json` 中记录；要做严格复现，应核对该提交。无需重新复制分支里的 `augmentation/`。

## 数据与模型准备

把团队分享或公开下载的原始 val ZIP 放到 `<workspace>/data/genimage_test.zip`。不需要解压整个文件。

数据/权重已存在时，核验并生成固定清单：

```bash
python -m evaluation.prepare
```

文件缺失且确实需要下载时，显式运行：

```bash
python -m evaluation.prepare --download-data --download-models
```

需要 `curl` 和网络访问；原始 ZIP 约 25.4 GB。准备过程不使用 GPU，但包含哈希扫描和下载，可通过 CPU 分区提交较长的准备任务。已有文件哈希不符会停止，不自动覆盖。不要把安装、下载当作每次启动的必经步骤。

`--config` 指定的相对配置文件位置相对于仓库根目录解析；`--workspace` 优先于 `EVAL_WORKSPACE`。如需个人配置，可复制成被 Git 忽略的 `evaluation.local.json`，通过 `EVAL_CONFIG` 或 `--config` 指定，勿提交个人目录。

## 提交 Slurm

在仓库根目录提交；或者设置 `EVAL_REPO_ROOT` 指向自己的仓库。环境变量由作业继承。下面命令中的账户/QOS 是当前课程配置，每位同学仍需拥有相应权限。

```bash
source /etc/profile
module load slurm
mkdir -p logs
```

八源小测试，单 GPU：

```bash
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=00:15:00 \
  --output=logs/smoke_%j.log jobs/evaluate.sbatch smoke
```

八源全量，单作业内双 GPU 并行：

```bash
sbatch --output=logs/full_%j.log jobs/evaluate.sbatch parallel
```

单 GPU 顺序运行：

```bash
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=48G \
  --output=logs/full_single_%j.log jobs/evaluate.sbatch all
```

`parallel` 使用两张分配的 GPU，各顺序跑四来源；`all` 仅顺序跑八来源；`smoke` 每来源按固定清单取每类前 16 张，只用于功能检查，不能代表全量精度。

正式 GPU 作业成功后，用实际作业号替换 `GPU_JOB_ID`：

```bash
sbatch --dependency=afterok:GPU_JOB_ID \
  --output=logs/summary_%j.log jobs/aggregate.sbatch
```

直接在已分配 GPU 的交互会话中，也可以只测一个来源：

```bash
python -m evaluation.evaluate --generator BigGAN --run "$EVAL_RUN_ID" --smoke --batch-size 32 --workers 4
```

`EVAL_RUN_ID` 应由执行者设置为新的实验名称。已有同配置结果可恢复；代码、权重或其他签名不同会拒绝混用，需新运行名。不要通过覆盖历史配置来回避检查。

## 输出与统计

输出默认在 `<workspace>/runs/<EVAL_RUN_ID>/full/`。主要文件是各来源/条件的 NPZ、指标 JSON、失败 JSONL、样例和来源配置；汇总生成 CSV、`summary.json`、报告与三张图。

四种条件始终调用分支增强实现：原图、JPEG65、112 方形缩放后恢复、Pillow blur3。原始分辨率下先增强，再 CenterCrop(224) 和 CLIP 归一化。每条件重新编码，不保存完整增强图片数据集。

汇总只接受完整官方 val 的八源四条件。小测试输出放在 `smoke/`，不运行全量汇总。按默认规则被缩放拒绝的小图有独立错误记录，性能变化按有效图像 ID 与原图配对比较。

## 检查与限制

原生增强测试和评测测试分开：

```bash
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s evaluation/tests -v
```

需要真实 val 和评测依赖的显式检查：

```bash
python -m evaluation.check_adapter
```

这会比较 64 组真实图像/条件与分支原生文件流水线，不做 GPU 推理。Windows 若没有符号链接权限，原生测试中相关用例会报 WinError 1314；交接核验在目标 Linux 环境另跑完整原生测试，不把该权限错误当作通过。

当前加载器锁定官方参考头和 CLIP 的哈希。SD v1.4 训练模型的结构、预处理、checkpoint、标签和阈值尚未交付，不能直接替换权重。等交付明确后应增加单独模型入口、新配置和新运行名，保留官方参考。
