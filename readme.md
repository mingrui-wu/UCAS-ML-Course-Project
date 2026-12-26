# 中国科学院大学《机器学习》课程大作业

本次大作业占课程总评的 **30%**。请从以下两个项目中任选一个，完成数据准备、模型训练和评测，并提交实验报告。

| 选题 | 主要工作 | 提交内容 |
| --- | --- | --- |
| 项目一　视频空间理解 | 用自己构建的 1,000 条视频问答微调指定模型，分析训练前后的表现 | LoRA 适配器权重、配套配置和实验报告 |
| 项目二　自选课题 | 结合自己的专业或兴趣定义任务，自选模型、数据和评测方法 | 实验报告，说明自己的工作和实验结果 |

## 项目一　视频空间理解

### 完成项目的六个步骤
可以跟着文末的[项目一操作指南](#附录-项目一操作指南)逐步完成实验。

1. **熟悉任务。** 阅读四类题型和示例，了解模型需要从视频中判断什么、怎样回答。
2. **准备 1,000 条视频问答（QA），组成自己的训练集。** 这是本项目的核心。可以从课程提供的视频和自动标注工具入手，也可以自己收集视频、设计标注方法。
3. **微调模型。** 在国科大智算平台上，用准备好的 1,000 条问答微调 `Qwen2.5-VL-3B-Instruct`。训练脚本和配置由课程组统一提供。
4. **在公开验证集上自测。** 用课程评测脚本比较微调前后四类题的得分。**验证集得分不计入项目成绩。**
5. **提交 LoRA 适配器权重和配套配置。** 课程组在私有测试集上统一评测，模型表现这一项满分 **20 分**。
6. **提交实验报告。** 说明如何构建训练集，结合评测结果和具体样例分析微调的效果。

### 题型和回答方式

模型的输入是一段 RGB 视频和一个英文问题。题目中的时间从当前视频片段的开头算起。

| 题型 | 问题 | 回答格式 |
| --- | --- | --- |
| T1 绝对距离 | 在指定时刻，两个物体可见表面之间的最近距离是多少？ | 以米为单位，只写数字，如 `4.42` |
| T2 相对方位 | 站在 A 旁边，面向 B，C 在哪个方向？ | `front-left`、`front-right`、`back-left`、`back-right` |
| T3 物体运动 | 在指定时间段内，以区间开始时的相机视角为准，目标在场景中朝哪个方向移动？ | `forward`、`backward`、`left`、`right` |
| T4 相机运动 | 拍摄者在整段视频中的行进路线最符合哪一种描述？ | `straight`、`left turn`、`right turn`、`u-turn` |

单选题直接回答选项中的英文词或短语，不写 A、B、C、D，也不需要解释。

**T3 示例**

> From 4.00 to 7.00 seconds, which way does the white compact car (as seen at 6.00 seconds) move in the scene using the camera's viewpoint at the start of that interval: forward, backward, left, or right?

这里用第 6 秒的画面指明是哪辆车。判断的是第 4 到第 7 秒之间的运动，方向以第 4 秒的相机视角为准。这道题的答案是 `backward`。

### 准备训练数据

本项目希望大家在相同的训练条件下，研究数据选择对模型空间理解能力的影响。请根据自己对任务的理解和实验观察，决定用哪些视频、怎样标注，以及各类题目在 1,000 条训练问答中各占多少。

课程提供一套自动标注工具和一个基础视频包，二者都可按需选用。视频包共 160 段，每段 30 秒。可以使用其中部分或全部视频，也可以完全使用自己收集的视频或其他合适的数据。

如果使用课程工具，请先克隆[课程仓库](https://github.com/mingrui-wu/UCAS-ML-Course-Project)，按[空间标注指南](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/spatial_pipeline/README.md)准备环境和模型权重。在 `spatial_pipeline/configs/course.yaml` 中设置视频目录后，从仓库根目录运行以下命令。

```bash
cd spatial_pipeline
python run_pipeline.py --config configs/course.yaml
```

默认输出在 `spatial_pipeline/data/course-output/dataset/`。可以在 `qa_pairs.json` 中查看问题、答案和标注依据。`train.json` 和 `dataset_info.json` 用于 LLaMA-Factory 训练。

示例配置中的 `qa.max_samples_per_task` 将每类题的上限设为 100 条，一批最多生成 400 条。准备正式训练集时，可以调高各类题的上限，也可以合并多批候选，再选出 1,000 条用于训练。具体操作见[问答格式与导出说明](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/spatial_pipeline/docs/spatial-qa.md)。

数据清洗是可选的。建议抽查一些视频和问答，看看题目能否明确指向某个物体、答案是否正确。也可以对照验证集，观察各类题目和答案的分布有何差异。

根据抽查结果，可以修改自动标注流程、调整各类题目的比例，或重新审阅和润色问答。审阅时也可以借助大语言模型（LLM）。

### 模型和训练预算

项目一使用 LLaMA-Factory 进行监督微调（SFT）。每次正式训练使用 **1,000 条问答，每条训练一次**。同一段视频可以对应多道题，每道题单独计一条。可以在相同预算下做多组实验，比较不同的数据方案。

为了在相同条件下比较不同训练数据的效果，所有同学统一使用课程组提供的训练脚本和固定配置。**正式训练时只修改训练数据目录，学习率、批大小、梯度累积步数等参数均保持不变。**

| 项目 | 统一设置 |
| --- | --- |
| 基座模型 | `Qwen2.5-VL-3B-Instruct` |
| 微调方式 | BF16，LoRA，不量化 |
| LoRA 参数 | Rank 16，Alpha 32 |
| 训练轮数 | 1 个 epoch |
| 视频采样 | 每段视频均匀采样 8 帧，每帧最多 263,424 像素 |

建议在国科大智算平台上选择 **H20-20G** 资源。可以先按 [Gemini 操作指南](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/gemini_demo/README.md)熟悉平台。指南中的 4-bit QLoRA 配置仅用于演示，正式训练请使用课程提供的 BF16 LoRA 配置。

### 验证与测试

公开验证集包含 WTours 伊斯坦布尔（Istanbul）的 **44 段视频、100 道题及参考答案，每类 25 道**。请将 WTours 的 Istanbul 视频和验证集问答留作验证，不用于训练。

请用课程评测脚本分别评测基座模型和微调后的模型，在报告中列出四类题的得分。验证集用于检查模型输出、分析错误和比较不同的数据方案，得分不计入项目成绩。

| 题型 | 指标 | 计算方法 |
| --- | --- | --- |
| T1 | 平均相对准确率（MRA） | 每题计算相对误差，统计满足的误差容限占比，再对全部 T1 题取平均 |
| T2、T3、T4 | 准确率（ACC） | 分别计算每类题中回答正确的题数占比 |

T1 的相对误差按 `|预测距离 − 参考距离| / 参考距离` 计算。评分使用 `metadata.value` 中保留原始精度的参考距离，依次判断相对误差是否小于或等于 5%、10%、15%、…、50%。

例如，参考距离为 10 米，模型回答 `12`，相对误差为 20%。在 10 个容限中，从 20% 到 50% 的 7 个都满足，该题得分为 0.7。

单选题比较选项文本，忽略大小写、常见空格和连字符差异。未作答或无法解析的回答按零分计入。

**私有测试集**使用课程组自行采集的视频，不对外公开。请提交最终的 LoRA 适配器权重及配套配置。课程组将沿用验证集的评测方法统一测试，根据测试结果评定项目一的模型表现分（满分 20 分）。

## 项目二　自选课题

可以结合自己的专业或兴趣，选择一个适合视觉语言模型（VLM）或大语言模型（LLM）的任务。基座模型、训练数据规模、训练方法和评测指标由自己决定。

**开始前请先发邮件给助教确认选题。** 简要说明要解决的问题、模型的输入和输出、数据来源、准备如何构建训练样本，以及打算怎样评价结果。

可以使用开源模型和公开数据。请在报告中写清楚已有项目提供了什么、自己完成了哪些工作。例如，针对某一专业问题重新设计标注规则，补充原数据中缺少的样本，或设计实验比较两种处理方法。直接在现成数据集上复现开源项目，缺少自己的数据构建、方法设计或实验分析，会影响项目成绩。

请使用独立的验证集或测试集评估模型。建议选取一个合适的基线进行比较，说明自己的方法在哪些样本上有效，在哪些情况下仍有困难。

## 实验报告

两个项目都需要提交一份简要的实验报告。报告可按以下四部分组织。

1. **任务与数据**　介绍任务、数据来源、样本数量和构建方法。项目一请列出四类训练题的数量，项目二请说明如何划分训练和评测数据。
2. **训练设置**　记录使用的模型、微调方法、主要超参数和实际训练量。
3. **实验结果**　用表格列出各项指标。项目一列出四类题在微调前后的得分，项目二说明评测指标和对照方法。
4. **结果分析**　结合具体样本解释结果。可以挑几道训练后由错变对、或由对变错的题，分析这些变化与训练数据的关系。

报告评分主要看自己完成了哪些工作、实验设计是否合理、分析是否有实验结果支持。没有取得预期提升的尝试也可以写进报告，说明尝试的理由、观察到的现象和可能的原因。

## 成绩计算

课程总评由平时成绩（30%）、大作业（30%）和期末考试（40%）组成。

大作业按百分制评分。完成所选项目即可获得 60 分，其余 40 分按下表计算。

| 选题 | 完成项目 | 实验报告 | 最终模型在私有测试集上的表现 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 项目一　视频空间理解 | 60 分 | 20 分 | 20 分 | 100 分 |
| 项目二　自选课题 | 60 分 | 40 分 | — | 100 分 |


## 附录 项目一操作指南

第一次做视频问答，可以按下面的顺序跑一遍。前半程在自备的机器（私有服务器/个人电脑）上准备数据，后半程在学校的 Gemini 智算平台训练和评测。**等训练集准备好再启动 Gemini 的 GPU 实例。**

下面以课程源视频和自动标注工具为例。已按课程格式自行准备好训练集的同学，可以从第 5 步末尾的打包命令开始。

在终端里逐段运行命令。遇到 `python - <<'PY'` 这样的开头，要一直复制到最后单独一行的 `PY`。等上一段运行结束、确认结果符合说明后，再执行下一段。

### 第 1 步　在课程空间找到数据

登录学校 **SEP 门户 → 常用系统 → 智算平台**，切换到课程空间 **机器学习-315348**，打开「数据集」。三个数据集的用途如下。

| 数据集 | 包含的内容 | 什么时候用 |
| --- | --- | --- |
| `ML-Course-VideoQA-Demo` | 199.95 KB。12 段短视频、27 条训练问答和 9 条测试问答 | 可选。配合 [Gemini 入门教程](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/gemini_demo/README.md)熟悉平台，做正式项目可以跳过 |
| `ML-Course-SpatialQA-demoVideos` | `UCAS-ML-Train-Clips.zip`，2.93 GB。8 个城市各 20 段视频，共 160 段，只有视频，没有问答 | 准备训练数据。使用课程视频的同学现在下载这一份 |
| `ML-Course-SpatialQA-val100` | `Istanbul_Val100_30s.zip`，939.45 MB。44 段视频、100 道题、参考答案及标注信息 | 在 Gemini 上评测时挂载，留作验证 |


打开 `ML-Course-SpatialQA-demoVideos` 的详情页，下载 `UCAS-ML-Train-Clips.zip`。把它放在**标注机器**的个人主目录下，保留原文件名。下文用 `$HOME` 表示这个目录。如果用的是远程服务器，请在文件传输工具中打开服务器的个人主目录，将 ZIP 上传到这里。

### 第 2 步　在自备机器上安装标注工具

课程标注工具需要一台有GPU、已安装 Conda 的机器（以下以linux系统为例，其他系统类似）。打开终端，先检查能否看到显卡、Conda 版本和刚才下载的文件。

```bash
nvidia-smi
conda --version
ls -lh "$HOME/UCAS-ML-Train-Clips.zip"
```

新建一个名为 `spatial-course` 的 Python 环境，下载课程代码并安装依赖。已经克隆过仓库的同学可以跳过 `git clone`，进入自己的 `spatial_pipeline` 目录。

```bash
conda create -n spatial-course -c conda-forge python=3.12 pip git curl ffmpeg -y
conda activate spatial-course
cd "$HOME"
git clone https://github.com/mingrui-wu/UCAS-ML-Course-Project.git
cd UCAS-ML-Course-Project/spatial_pipeline
bash scripts/setup_course_env.sh --active-env
```

安装结束时，终端应显示显卡名称和 `all four model entry points imported`。接下来下载标注所需的权重，首次下载需要访问 Hugging Face 和 ModelScope。（可考虑使用HF镜像站以规避访问huggingface的代理需求）

```bash
python scripts/prepare_models.py --sam31-source modelscope
```

这里下载的 Qwen2.5-VL-7B 用于识别和描述视频中的物体。到 Gemini 上微调时使用课程提供的 **3B** 模型。安装和下载遇到问题时，参见[空间标注指南](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/spatial_pipeline/README.md)。

### 第 3 步　先用一段视频试跑

第 3 到第 5 步都在 `spatial_pipeline` 目录执行。首次运行时，先执行这一段。

```bash
conda activate spatial-course
cd "$HOME/UCAS-ML-Course-Project/spatial_pipeline"
export SDL_AUDIODRIVER=dummy SDL_VIDEODRIVER=dummy
```

解压后，`data/source/clips/` 里应有 **160** 个 MP4 文件。先复制其中一段到工具默认读取的 `data/input/`。

```bash
python -m zipfile -e "$HOME/UCAS-ML-Train-Clips.zip" data/source
ls data/source/clips/*.mp4 | wc -l
mkdir -p data/input
cp "$(find data/source/clips -maxdepth 1 -name '*.mp4' | sort | head -n 1)" data/input/
python run_pipeline.py --config configs/course.yaml
```

看终端最后输出的状态和问答数量。下面两个文件可以用文本编辑器打开。

| 文件 | 看什么 |
| --- | --- |
| `data/course-output/run_summary.json` | 哪些视频处理成功、失败原因、总题数和各题型数量 |
| `data/course-output/dataset/qa_pairs.json` | 每道题的编号、视频路径、题型、问题、答案和标注依据 |

遇到 `empty_dataset` 或 `completed_with_failures` 时，先看第一份文件。视频处理成功但没有生成题目，可以再加几段视频。若模型加载或显卡报错，先处理报错，再重试同一条命令。

### 第 4 步　增加视频，生成更多候选题

示例配置每类最多出 100 道题。下面另存一份 `configs/candidates.yaml`，将每类候选题的上限调到 2,000。这个数字只影响生成候选题，正式训练仍用 1,000 条。

```bash
python - <<'PY'
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("configs/course.yaml").read_text())
cfg["qa"]["max_samples_per_task"] = dict.fromkeys(["T1", "T2", "T3", "T4"], 2000)
Path("configs/candidates.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

可以自己挑选视频复制到 `data/input/`。下面演示如何从视频包中选出 20 段，包含刚才试跑的第一段。

```bash
python - <<'PY'
from pathlib import Path
import random, shutil

n = 20
clips = sorted(Path("data/source/clips").glob("*.mp4"))
rest = clips[1:]
random.Random(42).shuffle(rest)
for video in [clips[0], *rest[:n-1]]:
    shutil.copy2(video, Path("data/input") / video.name)
PY
python run_pipeline.py --config configs/candidates.yaml
```

在 `run_summary.json` 里查看 `dataset.samples`。如果不足 1,000，可将上一段中的 `n = 20` 改为 `40`、`80` 或 `160`，重新执行该段。保留已经放入 `data/input/` 的视频。相同配置下，工具会复用已完成的感知结果，按当前输入目录重新汇总问答。

### 第 5 步　选出 1,000 道题，导出训练集

建议先打开几道题对应的视频，按题目中的时间看看画面。比如，同一画面里有两辆白车，问题里的描述能否确定是哪一辆？如果某类题的答案大多是同一个方向，训练后模型会怎么答？

下面给出一个最简单的做法，从所有候选中随机抽取 1,000 条，记录题号并打印各题型数量。可以自行设计筛选方法，只要将最终选中的 1,000 个题号保存为 `data/ids.json` 中的 JSON 数组，就能沿用后面的导出命令。

```bash
python - <<'PY'
import json, random
from collections import Counter
from pathlib import Path

rows = json.loads(Path("data/course-output/dataset/qa_pairs.json").read_text())
if len(rows) < 1000:
    raise SystemExit(f"目前只有 {len(rows)} 道候选题，请回到第 4 步增加视频。")
chosen = random.Random(42).sample(rows, 1000)
Path("data/ids.json").write_text(json.dumps([q["id"] for q in chosen], indent=2))
print("共", len(chosen), "道题，各题型数量", dict(Counter(q["task"] for q in chosen)))
PY
```

看到总数为 1,000 后，导出问答和对应的视频。导出工具会新建 `data/train_1000/`。如果它已经存在，先将旧目录改名备份。

```bash
spatial-qa-export \
  --canonical data/course-output/dataset/qa_pairs.json \
  --ids data/ids.json \
  --output data/train_1000 \
  --dataset-name spatial_qa && ls data/train_1000
```

终端应显示 `1000 samples`。导出目录里有 `train.json`、`dataset_info.json`、`videos/` 和 `manifest.json`。同一段视频可以对应多道题，视频文件数通常小于 1,000。请保留 `manifest.json`，其中有写报告时要用的题型分布和题号。

**打包训练集和代码。** 请在课程仓库的 `spatial_pipeline/` 目录操作。自备训练集的同学可将符合[导出格式](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/spatial_pipeline/docs/spatial-qa.md)的训练目录放在 `data/train_1000/`，视频路径相对于这个目录填写。

```bash
(cd data && test -s train_1000/train.json && python -m zipfile -c "$HOME/train_1000.zip" train_1000)
(cd .. && test -f train/train.sh && test -f eval/eval.sh && python -m zipfile -c "$HOME/course_code.zip" train eval)
ls -lh "$HOME/train_1000.zip" "$HOME/course_code.zip"
```

两个 ZIP 都在标注机器的个人主目录。若用远程服务器，将这两个文件下载到打开 Gemini 网页的电脑上。**不用上传标注模型权重、感知中间结果或整份源视频包。**

### 第 6 步　在 Gemini 创建自己的项目

回到 **机器学习-315348** 课程空间。如果账号可以创建数据集，建议先在「数据集」中上传 `train_1000.zip`，作为自己的私有训练数据集，取一个容易识别的名字，如 `my-spatialqa-train`。上传完成后，进入 **项目 → 创建项目**。

| 配置项 | 选择 |
| --- | --- |
| 项目名称和公开性 | 自行命名，选择私有 |
| 代码 | 本地代码。点击「创建」后上传 `course_code.zip` |
| 镜像 | 课程提供的 `ml-course-llamafactory` |
| 镜像 Tag | `20261104194308`，即此前测试所使用的版本 |
| 预训练模型 | `Qwen2.5-VL-3B-Instruct` |
| 数据 | 自己刚上传的训练集，以及课程的 `ML-Course-SpatialQA-val100` |
| 最长运行时间 | 建议预留至少 2 小时，首次操作可预留 3 小时 |

这里的「挂载」是指把选中的数据集和模型接入开发环境。启动后就能在终端里找到它们。**无需挂载 Demo 或源视频包。**

如果账号不能创建数据集，可以先只挂载 Val100。进入开发环境后，若平台允许上传这个大小的文件，可在 JupyterLab 左侧文件浏览器中进入 `/gemini/code`，点击上传按钮，把 `train_1000.zip` 放到这里。

进入 **开发 → 初始化开发环境实例**，选择 **H20-20G，1 卡**，开发工具选 **JupyterLab**。点击「确定」，等状态变为「运行中」，再点击「进入开发环境」。打开 JupyterLab 的 **Terminal**，后面的操作都在这个终端完成。

### 第 7 步　在 Gemini 解压并核对文件

先检查代码。如果已经看到 `train/` 和 `eval/`，可以跳过解压代码的命令。

```bash
cd /gemini/code
ls
```

如果还没解压 `course_code.zip`，执行下面这行。

```bash
python -m zipfile -e course_code.zip .
```

如果解压后看到的是 `course_code/` 文件夹，先执行 `cd course_code`，进入包含 `train/` 和 `eval/` 的目录。检查显卡和训练环境，再查找两个 ZIP 文件。

```bash
ls train/train.sh eval/eval.sh
nvidia-smi
command -v llamafactory-cli
python - <<'PY'
import torch, av, flash_attn, peft, transformers
print("可见 GPU 数量", torch.cuda.device_count())
PY
df -h /gemini/code
find -L /gemini -maxdepth 6 -type f \( -name 'train_1000.zip' -o -name 'Istanbul_Val100_30s.zip' \) -print
```

应看到两个脚本、1 张 GPU、`llamafactory-cli` 的路径和两个 ZIP 的完整路径。如果没有找到 ZIP，先检查数据集挂载或上传位置。缺少训练命令、出现 `ModuleNotFoundError` 或 GPU 数量不对时，先核对课程镜像和资源配置。

**平台不会自动解压数据集。** 将下一段前两行引号内的文字替换成刚才找到的路径，保留双引号。下面用 `/gemini/code/course_work` 存放数据和实验结果。确认这个位置可写，且有空间存放解压后的视频和训练检查点。如果要换目录，请将下面两段中的 `/gemini/code/course_work` 一起替换。

```bash
TRAIN_ZIP="替换为 train_1000.zip 的完整路径"
VAL_ZIP="替换为 Istanbul_Val100_30s.zip 的完整路径"
WORK=/gemini/code/course_work
mkdir -p "$WORK"
python -m zipfile -e "$TRAIN_ZIP" "$WORK"
python -m zipfile -e "$VAL_ZIP" "$WORK/val100"
```

用下面这段命令设置目录。中途重新打开终端时，回到包含 `train/` 和 `eval/` 的目录，再运行这一段即可。

```bash
WORK=/gemini/code/course_work
TRAIN="$WORK/train_1000"
VAL="$WORK/val100"
RUN="$WORK/run01"
mkdir -p "$RUN"
ls "$TRAIN/dataset_info.json" "$TRAIN/train.json" "$VAL/qa_pairs.json"
```

最后，确认训练和验证问答都能找到对应的视频。

```bash
python - "$TRAIN" "$VAL" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path

train, val = map(Path, sys.argv[1:])
rows = json.loads((train / "train.json").read_text())
questions = json.loads((val / "qa_pairs.json").read_text())
videos = {q["video_path"] for q in questions}
print("训练问答", len(rows))
print("验证问答", len(questions), "视频", len(videos), "各题型数量", dict(Counter(q["task"] for q in questions)))
for path in [train / r["videos"][0] for r in rows] + [val / v for v in videos]:
    if not path.is_file():
        raise SystemExit(f"缺少视频 {path}")
print("已找到所有问答对应的视频")
PY
```

训练集应有 **1,000 条问答**，验证集应有 **100 道题、44 段视频，T1 到 T4 各 25 题**。如果数量不对，先检查解压路径和上传的数据包。

### 第 8 步　微调模型

在包含 `train/` 和 `eval/` 的目录运行下面这条命令。`"$TRAIN"` 指向刚才解压出的训练集目录，`OUTPUT_DIR` 指定本次实验的保存位置。训练参数已写在 `train/train.yaml` 中，保持原样即可。

```bash
OUTPUT_DIR="$RUN/adapter" bash train/train.sh "$TRAIN"
```

正常情况下，1,000 条问答训练一轮，每 4 条更新一次参数，共 **250 次参数更新**。训练结束后检查最终适配器的两个文件。

```bash
ls -lh "$RUN/adapter/adapter_model.safetensors" "$RUN/adapter/adapter_config.json"
```

如果提示找不到模型，先确认项目已挂载 `Qwen2.5-VL-3B-Instruct`。可用 `find -L /gemini/pretrain* /gemini/predata* -name config.json 2>/dev/null` 查找配置文件。找到对应的 3B 模型后，用 `export MODEL_DIR="模型所在目录"` 指定**包含 `config.json` 的文件夹**，再运行训练或评测命令。

### 第 9 步　用同一份 Val100 评测两次

先运行第一条命令评测基座模型（Base）。等它输出四项分数，再运行第二条，加载上一步训练好的适配器，评测微调后的模型（SFT）。

```bash
OUTPUT_DIR="$RUN/results" bash eval/eval.sh --data "$VAL"
```

```bash
OUTPUT_DIR="$RUN/results" bash eval/eval.sh --data "$VAL" --adapter "$RUN/adapter"
```

两次结果分别保存在 `results/base/` 和 `results/lora/`。每个目录里的 `metrics.json` 记录四项分数，`predictions.jsonl` 每行记录一道题的预测。用下面的命令可以直接比较。

```bash
python - "$RUN/results" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
base, sft = [json.loads((root / name / "metrics.json").read_text()) for name in ("base", "lora")]
print("指标      Base     SFT    变化（百分点）")
for key in ("T1_MRA", "T2_ACC", "T3_ACC", "T4_ACC"):
    print(f"{key:7} {base[key]:7.1%} {sft[key]:7.1%} {(sft[key]-base[key])*100:+7.1f}")
PY
```

写报告时，可以按题号 `id` 把两份预测与验证集的 `qa_pairs.json` 对照起来。比如，找一道微调前后回答发生变化的题，回看对应的视频，解释哪次回答更合理。

### 第 10 步　保存结果，提交作业

建议将最终适配器打成一个小包，再将两次评测结果另存一份，方便在自己的电脑上写报告。下面的压缩包名称可以自定。

```bash
(cd "$RUN/adapter" && python -m zipfile -c "$RUN/lora.zip" adapter_config.json adapter_model.safetensors)
(cd "$RUN" && python -m zipfile -c "$RUN/results.zip" results)
python -m zipfile -l "$RUN/lora.zip"
echo "$RUN"
```

在 JupyterLab 左侧文件浏览器中打开上面打印的目录，右键选择 **Download**，把两个 ZIP 下载到自己的电脑。确认 `lora.zip` 中有权重和配置两个文件，再回到 Gemini 的「开发」页面**停止开发环境**，释放 GPU。

| 文件 | 用途 |
| --- | --- |
| `lora.zip` | 提交。包含最终的 `adapter_model.safetensors` 和 `adapter_config.json` |
| 实验报告 | 提交。按本文「实验报告」一节说明数据、训练、结果和分析 |
| `results.zip` | 自留。用于核对分数、分析样例，验证集成绩不计入项目成绩 |

**重复实验时**，训练新模型可以把第 7 步的 `run01` 改成 `run02`。如果只想重新评测已有模型，保留原来的 `RUN` 和 `adapter` 路径，给本轮评测换一个目录名，例如将第 9、10 步中的 `results` 统一改成 `results_retry`。
