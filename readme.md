# UCAS 机器学习课程项目

[空间标注流水线](spatial_pipeline/README.md) 从 RGB 视频生成实例轨迹、深度、相机位姿和四类空间问答，并导出 LLaMA-Factory 可读取的训练数据。先按指南准备环境、模型和示例视频，再从课程仓库运行下面的命令。

```bash
cd spatial_pipeline
python run_pipeline.py --config configs/course.yaml
```

[Gemini Video-QA Demo](gemini_demo/README.md) 提供课程智算平台上的视频问答微调示例。
