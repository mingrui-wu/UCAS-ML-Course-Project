# 第三方许可与致谢

课程流水线代码沿用课程仓库的 Apache 2.0 许可。模型和示例视频由各自的发布方提供，使用时适用相应条款。 [Apache 2.0 许可证](LICENSE)

## 模型

| 模型 | 发布方与许可 |
| --- | --- |
| SAM 3.1 | Meta，适用 SAM License。 [权重](https://huggingface.co/facebook/sam3.1) · [对应代码与许可](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/LICENSE) |
| MoGe-2 ViT-L | MoGe，模型卡标注 MIT。 [权重](https://huggingface.co/Ruicheng/moge-2-vitl) · [源码](https://github.com/microsoft/MoGe) |
| Depth Anything 3 Nested Giant-Large 1.1 | Depth Anything 3，权重适用 CC BY-NC 4.0。 [模型卡](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) · [源码](https://github.com/ByteDance-Seed/depth-anything-3) |
| Qwen2.5-VL-7B-Instruct | Qwen，Apache 2.0。 [模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| LingBot-Map（可选位姿后端） | 许可和模型条款以项目页面为准。 [上游项目](https://github.com/Robbyant/lingbot-map) |

## Venice 示例视频

示例取自 Shashanka Venkataramanan、Mamshad Nayeem Rizve、Joao Carreira、Y.M. Asano 和 Yannis Avrithis 发布的 *Dora WalkingTours Dataset (ICLR 2024)*。数据集按 CC BY 4.0 发布。下载脚本从原始 Venice 视频生成课程片段，并将来源、许可和片段时段写入 `data/venice/source.json`。 [原始数据与 DOI](https://doi.org/10.21942/uva.25189275.v1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
