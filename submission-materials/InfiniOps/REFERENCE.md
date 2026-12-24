# References and assistance

测试卡型：MetaX C550。

1. NineToothed：https://github.com/InfiniTensor/ninetoothed 。使用其语言、编译及生成接口实现q/k预处理、W/U矩阵乘、归一化和GEMV原型；没有将手写Triton阶段描述为九齿生成。
2. InfiniOps：https://github.com/InfiniTensor/InfiniOps 。依据既有GDN递归契约与测试方程实现寄存器state和chunk候选，保留公共接口、索引及状态精度约定。
3. vLLM / FLA：https://github.com/vllm-project/vllm 、https://github.com/fla-org/flash-linear-attention 。参考chunk、wy_fast、chunk_delta_h、chunk_o及MetaX适配中的算法、分块和资源管理思路。相关源文件保留Apache-2.0、MIT及厂商原有许可说明；未复制外部kernel实现源码。
4. FlashAttention：https://github.com/Dao-AILab/flash-attention 。核对接口返回值，修正MetaX输出、LSE和空dropout mask适配。参考厂商接口声明与包装代码，未复制厂商实现源码；具体许可按各源文件声明。
5. MACA与mcBLAS接口声明：参考SDK公开头文件中的模块加载、launch及ABI声明，实现原生加载与独立GEMV实验适配，没有复制厂商实现源码。
6. 算法实现：chunk内三角求逆采用块下三角矩阵逆恒等式；跨chunk state更新使用高低位分解的三次FP16乘法减少累计误差，其他快速矩阵阶段为FP16操作数、FP32累加。这不等于全程精确FP32计算。
7. OpenAI Codex辅助完成实现、调试、独立参考测试、测量和材料整理。源码与实测快照的对应关系见核验表。

归一化融合和GDN候选存在已记录的模型token分歧，保持默认关闭。算子容差检查通过不等于模型验收通过；失败结果未改写为成功。
