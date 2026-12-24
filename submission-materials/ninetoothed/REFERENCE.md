# References and assistance

测试卡型：MetaX C550。

OpenAI Codex辅助复现并修复`_nt_exp_input`中的dtype条件编译兼容问题：将FP16/BF16的组合判断拆成等价分支，保持提升到FP32的语义。
使用既有emitter和数值测试，未复制外部实现源码。
