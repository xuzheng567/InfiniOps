# InfiniOps 赛题工作

测试卡型：MetaX C550。

本次完成Attention接口兼容修复、九齿算子生成接入、归一化与GDN性能候选。
源码仓库：https://github.com/xuzheng567/InfiniOps
源码分支：`2026-autumn-xuzheng567-1-1-models-1-2-3`。
GDN的q/k与W/U由九齿生成，其他计算阶段仍为手写Triton。
候选默认关闭；512输入token分歧尚未解决，未完成完整模型正确性验收。
