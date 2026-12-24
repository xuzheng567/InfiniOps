# References and assistance

测试卡型：MetaX C550。

OpenAI Codex辅助实现可选Torch初始化顺序修复及独立子进程退出回归测试。
使用linked Torch provider时，先导入原生模块再初始化Torch曾导致退出清理异常；先初始化Torch后正常退出。
包入口在安装Torch时先初始化它，保留Torch的可选依赖地位。直接使用原生模块的调用者也需满足该初始化顺序。
未复制外部实现源码。
