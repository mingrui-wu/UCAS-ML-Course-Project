# UCAS Machine Learning Course Project

国科大机器学习课程大作业 · 视频空间理解与多模态模型微调

本项目旨在探索**训练数据的构建与选择如何影响多模态大模型的空间理解能力**。在统一的训练预算和评测协议下，同学们可以自行收集视频、构建空间问答数据、设计数据筛选策略，并通过模型微调与实验分析，研究不同训练数据带来的性能差异。

## 项目准备进度（Milestones）

课程项目相关资源正在陆续完善，请关注本仓库的后续更新。

- [x] 基础 Video-QA 模型微调 Demo
- [x] 自动化空间标注与问答生成 Pipeline
- [x] 标准化训练数据导出
- [ ] 基础源视频包发布
- [ ] Validation / Test 数据集构建
- [ ] 完整训练配置与训练预算公布
- [ ] 正式项目要求及评估协议公布

目前已开放的工具可以正常使用，同学们可以提前准备环境、熟悉数据生成流程，并开展初步实验。其余课程资源将在近期陆续发布。

## 1. 空间标注与数据生成

**[Spatial Annotation Pipeline](spatial_pipeline/README.md)**

我们提供了一套从普通 RGB 视频自动生成空间问答训练数据的基础 Pipeline，包括：

- 视频切片与关键帧采样
- 基于 Qwen2.5-VL 的物体发现
- 基于 SAM 3.1 的视频实例分割与跟踪
- 基于 MoGe 和 Depth Anything 3 的空间几何估计
- 基于模板的空间问答生成
- LLaMA-Factory 训练数据导出

目前支持四类空间理解任务：

| Task | Description |
|---|---|
| Absolute Distance | 物体之间的绝对距离 |
| Relative Direction | 物体之间的相对空间方位 |
| Object Motion | 物体在场景中的运动方向 |
| Ego-motion | 相机自身的运动轨迹与转向 |

完成环境安装和模型准备后，只需指定输入视频目录并修改配置文件，即可运行完整的数据生成流程：

```bash
cd spatial_pipeline
python run_pipeline.py --config configs/course.yaml
```

该 Pipeline 作为课程提供的基础实现（Baseline），同学们可以直接使用，也可以自行修改其中的标注、数据生成与筛选策略。

详细安装与使用方法请参考 [Spatial Pipeline Documentation](spatial_pipeline/README.md)。

## 2. 模型微调

**[Gemini Video-QA Demo](gemini_demo/README.md)**

我们提供了基于 Qwen2.5-VL 和 LLaMA-Factory 的视频问答微调示例，以及在课程智算平台上运行训练任务的相关说明。

同学们可以通过该 Demo 熟悉：

- Video-QA 数据格式
- 模型微调环境与训练配置
- LoRA / QLoRA 微调
- 模型推理与结果检查

当前 Demo 主要用于验证训练流程。正式实验使用的模型、训练数据预算、训练步数及统一配置将在后续公布。

## 3. 课程数据与评估

*Coming soon.*

后续将提供基础源视频资源、公开验证集（Validation Set）及统一测试评估协议。

同学们也可以自行收集其他合适的视频，并使用提供的 Pipeline 或自行设计的方法构建训练数据。

## 4. 项目文档

- [课程项目教程](ML_Course_Project_Tutorial.pdf)
- [空间标注 Pipeline 使用指南](spatial_pipeline/README.md)
- [Video-QA 模型微调指南](gemini_demo/README.md)
- [空间问答数据格式与导出说明](spatial_pipeline/docs/spatial-qa.md)

本仓库将持续更新，请以最新公布的课程项目要求为准。
