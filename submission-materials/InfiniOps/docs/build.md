# 算子接入说明

测试卡型：MetaX C550。

MetaX九齿路径由`WITH_METAX`和`WITH_NINETOOTHED`构建选项启用，使用实现9。
`INFINI_OPS_ENABLE_NINETOOTHED_METAX_GDN=1`选择寄存器版，`chunk`选择矩阵版；未设置或0使用原生路径。
`INFINI_OPS_ENABLE_NINETOOTHED_METAX_NORM=rms|fused|1`分别选择归一化实验路径。
不支持的输入布局保留原生回退。算子公共接口不变。

实验路径尚未通过完整模型精度验收，默认关闭。独立数值测试不替代模型正确性验收。
