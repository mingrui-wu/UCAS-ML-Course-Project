# 空间问答生成与导出

在 `spatial_pipeline/` 目录安装基础依赖后，从 `object_rgb_sam31` 已完成的感知目录读取 `metadata.json`、掩码、深度、内参和位姿。每组 `--source` 参数传入一份元数据与对应的原始输入片段，多片段可重复传入该选项。

```bash
pip install -e .
spatial-qa-generate \
  --source data/output/venice_sam31/metadata.json data/venice/wtours_venice_30s.mp4 \
  --config configs/spatial_qa.yaml \
  --output data/qa/venice
spatial-qa-export \
  --canonical data/qa/venice/qa_pairs.json \
  --output data/qa/venice-sharegpt \
  --dataset-name spatial_qa
```

以上命令也可用 `python -m spatial_pipeline.qa.generate` 和 `python -m spatial_pipeline.qa.llamafactory` 运行。两者均使用新的输出目录，视频按 SHA-256 命名并逐字节复制。问句时间以视频首个解码帧的 PTS 为零点，生成时按帧号核验元数据时间。各输入片段及元数据的 SHA-256、有效和拒绝候选数、采样配置记录在生成目录的 `manifest.json` 中。

| 任务 | 答案计算 | 候选单位 |
| --- | --- | --- |
| T1 绝对距离 | 将同帧掩码和合法 MoGe 深度反投影，以 KD-tree 查两片可见表面的最近点 | 同帧无序对象对 |
| T2 相对方向 | 在参考相机的 XZ 平面，以 A 朝 B 为正前方判断 C 所在象限 | 同帧有序三元组 |
| T3 对象运动 | 对同一 SAM 轨迹的世界坐标求位移，旋转至该区间起始相机坐标系后按主方向分类 | 满足时长和观测数的轨迹区间 |
| T4 相机运动 | 从 DA3 C2W 平移序列计算水平轨迹的首尾行进方向，检查中段转向一致性 | 整段输入片段 |

对象指称优先使用锚点唯一匹配的原始实例描述。旧元数据可以使用可区分的外观描述或唯一的类别名。相同指称会在同帧或所查询的时间区间内被拒绝。T1/T2 会拒绝包含明显掩码重叠的对象组合，拒绝原因记为 `overlapping_instance_masks`。T1/T2 缺少足够可见对象的关键帧单独计入 `unavailable_contexts`。T3 的轨迹级资格失败和区间级拒绝均记录原因。候选按固定输入顺序枚举，再按任务限额和种子抽样。给定同一配置和输入顺序可复现输出。

[规范 JSON Schema](spatial-qa.schema.json) 定义 `qa_pairs.json`。每条记录以字符串保存答案，按任务在元数据记录精确数值、单位、几何帧号、片段秒数和对象 ID 等证据。米制量来自模型估计。几何和视频抽查可以检查标注的自洽性，米制误差仍需用实测距离校准。

## 导出所选样本

可重复传入 `--canonical` 合并多个规范集合。将所选 QA ID 保存为 JSON 字符串数组，通过 `--ids ids.json` 传入。每条 QA 单独生成一对 user/assistant 消息，user 消息带一个 `<video>`，`videos` 路径相对于导出目录。导出清单记录源集合散列、ID、任务分布和视频散列。

将导出目录同时设为 LLaMA-Factory 的 `dataset_dir` 和 `media_dir`，并将 `dataset` 设为导出时传入的 `--dataset-name`。课程仓库的 [gemini_demo 预检](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/main/gemini_demo/scripts/preflight.py) 可直接检查该目录。

```bash
python ../gemini_demo/scripts/preflight.py --data data/qa/venice-sharegpt --dataset spatial_qa
python -m pytest -q tests/test_spatial_qa.py
```

在课程仓库中可直接运行上述预检命令。独立复制流水线目录时，使用课程仓库的预检脚本路径。
