# UCAS 机器学习课程 · 空间标注流水线

课程入口接收一个 RGB 视频目录，自动切片、发现可区分的物体、跟踪并估计深度与相机位姿。它生成四类空间问答，并将规范 QA 和 LLaMA-Factory 训练数据保存在同一个目录。

## 1. 准备环境

先从课程仓库根目录进入 `spatial_pipeline/`，后续命令均在该目录执行。需要 Linux、Python 3.12、NVIDIA CUDA GPU、curl 和 FFmpeg。安装脚本创建独立环境，检查 PyTorch CUDA 和模型入口。

```bash
cd spatial_pipeline
bash scripts/setup_course_env.sh
source data/envs/course-sam31/bin/activate
```

## 2. 准备模型

```bash
python scripts/prepare_models.py --sam31-source modelscope
```

默认写入 `ckpts/`。SAM 3.1 可从 ModelScope 获取，脚本校验官方权重的 SHA-256。选择 Hugging Face 时需要先获得 SAM 权限并登录。其他权重和依赖也固定到指定版本。 [模型与版本](scripts/prepare_models.py)

## 3. 下载 Venice 示例

```bash
python scripts/download_example_data.py
```

脚本核对原始 Venice 文件大小和官方 MD5，生成 30 秒样例和前 5 分钟片段。先使用 30 秒样例，确认环境和输出。 [Dora WalkingTours 数据与许可证](https://uvaauas.figshare.com/articles/dataset/Dora_WalkingTours_Dataset_ICLR_2024_/25189275)

## 4. 准备输入目录

```bash
mkdir -p data/input
cp data/venice/wtours_venice_30s.mp4 data/input/
```

把要处理的视频放在同一目录的顶层。常用 MP4、MOV、MKV、AVI、WebM 和 M4V 容器均可读取。流程按文件名顺序处理，按内容哈希跳过重复文件。长视频默认切成互不重叠的 30 秒片段。

## 5. 修改课程配置

首次运行只需核对 [configs/course.yaml](configs/course.yaml) 的 `input_dir`、`output_dir`、`model_root` 和 `device`。相对路径以 YAML 所在目录为准。

默认每秒约采样 5 个跟踪帧和 1 个几何帧，每段最多选 8 条实例短语，在 5 张几何帧上做发现。采样使用视频的解码时间戳，实际帧数随源帧率和缺帧变化。几何帧与对应的跟踪帧共享源帧号。可在 `qa` 中调整启用任务、各任务上限和随机种子。默认上限用于示例运行。

## 6. 一条命令运行

```bash
python run_pipeline.py --config configs/course.yaml
```

在 `data/course-output/` 查看结果。

| 路径 | 内容 |
| --- | --- |
| `clips/` | 片段视频、跟踪、掩码、几何和 `metadata.json` |
| `dataset/` | `qa_pairs.json`、`train.json`、`dataset_info.json`、视频和数据清单 |
| `resolved_config.yaml` | 本次使用的配置 |
| `run_summary.json`、`run.log` | 成功、复用、重复、失败和样本数 |

重复执行同一命令可复用源视频与感知配置均一致的完成片段。失败片段可再次处理，旧的诊断产物保存在 `previous_attempts/`。空数据集和失败都会给出非零退出码。发生部分失败时，成功片段仍可导出，先查看 `run_summary.json` 再使用数据。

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
