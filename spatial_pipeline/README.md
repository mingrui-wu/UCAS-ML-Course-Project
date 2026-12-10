# UCAS 机器学习课程 · 空间标注流水线

课程入口接收一个 RGB 视频目录，自动切片、发现可区分的物体、跟踪并估计深度与相机位姿。它生成四类空间问答，并将规范 QA 和 LLaMA-Factory 训练数据保存在同一个目录。

## 1. 环境准备

本项目主要面向具有 NVIDIA GPU 的 Linux 服务器。请提前准备 Conda（Anaconda 或 Miniconda），并确保服务器可以正常使用 GPU。

### 1.1 获取项目代码

```bash
git clone https://github.com/mingrui-wu/UCAS-ML-Course-Project.git
cd UCAS-ML-Course-Project/spatial_pipeline
```

如果已经克隆仓库，直接进入 `spatial_pipeline/` 即可。以下命令均在该目录执行。

### 1.2 创建 Conda 环境

建议使用独立的 Python 3.12 环境，不要在 Conda base 环境中安装项目依赖。

```bash
conda create -n spatial-course -c conda-forge \
    python=3.12 pip git curl ffmpeg -y
conda activate spatial-course

python --version
nvidia-smi
```

### 1.3 安装项目及模型依赖

```bash
bash scripts/setup_course_env.sh --active-env
```

脚本直接在当前激活的 Conda 环境中安装依赖，不会再创建一层 venv。脚本统一管理 PyTorch、Torchvision、xFormers 及 MoGe、Depth Anything 3、Qwen2.5-VL、SAM 3.1 的依赖版本；模型源码版本在 [pyproject.toml](pyproject.toml) 中固定。

默认 PyTorch 安装配置为 PyTorch 2.7.1、Torchvision 0.22.1、xFormers 0.0.31，使用 CUDA 12.6 wheel。请确保服务器的 NVIDIA 驱动与该版本兼容。如果使用其他 CUDA/PyTorch 环境，请相应调整 [安装脚本](scripts/setup_course_env.sh) 中的版本，保持 PyTorch、Torchvision 和 xFormers 兼容。

也可以不使用 Conda。如果已具备 Python 3.12、Git、curl 和 FFmpeg，原 venv 安装方式仍然可用：

```bash
bash scripts/setup_course_env.sh
source data/envs/course-sam31/bin/activate
```

两种方式任选其一，不需要同时执行。

### 1.4 检查环境

安装脚本结束前会自动运行 `pip check`，检查 CUDA 和四个模型的导入。也可在当前环境手动复查：

```bash
python -m pip check
export SDL_AUDIODRIVER=dummy
export SDL_VIDEODRIVER=dummy

python - <<'PY'
import torch
from moge.model.v2 import MoGeModel
from depth_anything_3.api import DepthAnything3
from transformers import Qwen2_5_VLForConditionalGeneration
from sam3.model_builder import build_sam3_multiplex_video_predictor

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available"
print("GPU:", torch.cuda.get_device_name(0))
print("All model dependencies imported successfully.")
PY
```

如果 CUDA 可用且四个模型均成功导入，说明基础运行环境已准备完成。实际模型推理将在后续示例运行中验证。

## 2. 下载模型权重

项目提供统一的模型下载脚本：

```bash
python scripts/prepare_models.py --sam31-source modelscope
```

默认下载以下四个模型：

| Model | Usage |
|---|---|
| Qwen2.5-VL-7B-Instruct | 物体发现与描述 |
| SAM 3.1 | 视频实例分割与跟踪 |
| MoGe-2 ViT-L | 深度与相机内参估计 |
| Depth Anything 3 Nested | 相机位姿估计 |

权重默认保存在：

```text
ckpts/
├── qwen2.5-vl-7b-instruct/
├── sam3.1/
├── moge-2-vitl/
└── da3-nested-giant-large-1.1/
```

上述命令从 ModelScope 下载 SAM 3.1（校验官方权重 SHA-256），其余模型从 Hugging Face 下载。如果选择 Hugging Face 下载 SAM 3.1，需先获得模型访问权限并登录。各模型版本见 [模型下载脚本](scripts/prepare_models.py)。

如需单独下载某个模型，例如 SAM 3.1：

```bash
python scripts/prepare_models.py --models sam31 --sam31-source modelscope
```

如果服务器已经具有相应的模型权重，可以复用已有权重。将 `model_root` 指向包含上述模型子目录的路径；若目录布局不同，可通过配置中的 `depth`、`pose`、`captioner`、`sam31` 各自的 `model_path` 覆盖默认路径。请保持权重版本兼容。下载脚本也支持 `--model-dir` 指定保存位置。

## 3. 下载示例视频

首次使用建议先运行 Venice 示例：

```bash
python scripts/download_example_data.py
```

该脚本从公开的 [DORA WalkingTours Dataset](https://uvaauas.figshare.com/articles/dataset/Dora_WalkingTours_Dataset_ICLR_2024_/25189275) 下载 Venice 原始视频，核对文件大小和官方 MD5，并生成 30 秒和 5 分钟测试片段。原始视频约 4.91 GB，请预留足够的存储空间。

准备输入目录：

```bash
mkdir -p data/input
cp data/venice/wtours_venice_30s.mp4 data/input/
```

同学们也可以使用自己准备的 RGB 视频。把视频放在输入目录顶层即可，支持 MP4、MOV、MKV、AVI、WebM 和 M4V。长视频默认切成互不重叠的 30 秒片段；内容重复的输入会被跳过。

## 4. 配置 Pipeline

打开 [configs/course.yaml](configs/course.yaml)：

```yaml
pipeline: course
input_dir: ../data/input
output_dir: ../data/course-output
model_root: ../ckpts
device: cuda:0

clip_duration_s: 30
tracking_fps: 5
geometry_fps: 1
max_instance_prompts: 8
discovery_frames: 5

qa:
  enabled_tasks: [T1, T2, T3, T4]
  max_samples_per_task: {T1: 100, T2: 100, T3: 100, T4: 100}
  seed: 0
```

| Parameter | Description |
|---|---|
| `input_dir` | 输入视频目录 |
| `output_dir` | 标注结果与训练数据输出目录 |
| `model_root` | 模型权重目录 |
| `device` | 使用的 GPU |
| `clip_duration_s` | 长视频切片长度（秒） |
| `tracking_fps` | 物体跟踪采样频率 |
| `geometry_fps` | 空间几何估计采样频率 |
| `max_instance_prompts` | 每段视频最多选择的实例描述数量 |
| `discovery_frames` | 用于发现物体的代表帧数量 |
| `qa.enabled_tasks` | 启用的空间问答任务 |
| `qa.max_samples_per_task` | 整个批次各类 QA 的样本上限 |
| `qa.seed` | 随机采样种子 |

相对路径以 YAML 文件所在目录为基准。`tracking_fps` 和 `geometry_fps` 必须为正整数，前者必须是后者的整数倍。采样使用实际视频时间戳，几何帧与对应的跟踪帧共享源帧号。

首次运行建议保留默认设置。QA 样本上限仅用于示例运行，并非正式课程训练预算。完成基础验证后，同学们可以根据自己的数据构建策略修改参数。

## 5. 运行完整 Pipeline

确认已激活安装依赖时使用的环境（Conda 用户执行 `conda activate spatial-course`，venv 用户执行 `source data/envs/course-sam31/bin/activate`）。

```bash
export SDL_AUDIODRIVER=dummy
export SDL_VIDEODRIVER=dummy
python run_pipeline.py --config configs/course.yaml
```

Pipeline 自动完成视频切片、物体发现、实例跟踪、空间几何估计、QA 生成和训练数据导出。

重复执行同一命令可复用源视频与感知配置均一致的完成片段。失败片段可再次处理，旧的诊断产物保存在 `previous_attempts/`。空数据集和失败都会给出非零退出码。发生部分失败时，成功片段仍可导出，先查看 `run_summary.json` 再使用数据。

## 6. 检查运行结果

默认输出目录为：

```text
data/course-output/
├── clips/
│   └── ...
├── dataset/
│   ├── qa_pairs.json
│   ├── train.json
│   ├── dataset_info.json
│   ├── manifest.json
│   └── videos/
├── resolved_config.yaml
├── run_summary.json
└── run.log
```

| 路径 | 内容 |
|---|---|
| `clips/` | 中间空间标注结果，可用于 Viewer 检查 |
| `dataset/qa_pairs.json` | 标准空间问答及标注依据 |
| `dataset/train.json` | LLaMA-Factory 训练样本 |
| `dataset/dataset_info.json` | 训练数据集注册信息 |
| `dataset/manifest.json` | 数据来源、样本统计及配置记录 |
| `resolved_config.yaml` | 本次使用的配置 |
| `run_summary.json` | 成功、失败、复用片段及样本数量 |
| `run.log` | 运行日志 |

可以执行以下命令检查生成的数据集：

```bash
python ../gemini_demo/scripts/preflight.py \
    --data data/course-output/dataset --dataset spatial_qa
```

如果生成非空数据集、运行状态正常且通过预检，则首次 Pipeline 运行完成。生成的 `dataset/` 可以用于后续模型微调实验。

请注意，自动生成的问答属于模型辅助标注结果。同学们应根据自己的实验目标对数据进行检查、筛选或进一步处理。

## 7. 查看标注

```bash
metadata=$(find data/course-output/clips -name metadata.json -print | sort | head -n 1)
python view_results.py --metadata "$metadata"
```

打开终端显示的地址，在只读页面查看实例、掩码和几何帧。每条候选的几何证据保存在规范数据的 `metadata` 字段。准备训练集前抽查对象指称和答案。T3 可能在遮挡或视角变化时把静止物体的可见表面质心偏移当成运动。

## 8. 用于 LLaMA-Factory

在 LLaMA-Factory 的训练 YAML 中使用导出的数据目录。在 `spatial_pipeline/` 目录启动训练时，默认输出可以这样填写。

```yaml
dataset: spatial_qa
dataset_dir: data/course-output/dataset
media_dir: data/course-output/dataset
video_fps: 2.0
video_maxlen: 60
```

每条记录包含一个用户问题、一个助手答案和一个原始 RGB 视频的相对路径。时间相关的题目需要在相关时刻附近采到帧。按显存、视频长度和题目时间调整帧率、帧数上限和视频分辨率。课程旧冒烟配置的两帧上限只用于检查训练链路。 [课程预检](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/gemini_demo/scripts/preflight.py)

如已有感知产物，可用单片段入口、独立 QA 命令或按 ID 导出。 [高级用法](docs/spatial-qa.md) · [发布文件清单](docs/release-files.txt) · [第三方许可与致谢](THIRD_PARTY_NOTICES.md)
