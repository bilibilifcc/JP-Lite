# JP-Lite · 源码与第三方资源

JP-Lite 的源码采用 [GNU Affero General Public License v3.0](LICENSE)（AGPL-3.0-only）。

本项目在 [EX 桌宠](https://github.com/bilibilifcc/ex-pet) 的 Windows 日语语音引擎基础上开发，保留了原始许可文本。主要改动包括分组量化的文本编码器、蒸馏投影、共享底座与角色 LoRA 的加载和计算，以及独立的训练与标注工具。修改日期为 2026-12-16。

训练依赖 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2/tree/66de777e06392c0f313600be03c43ef96658b244) 的 JP-Extra 实现。日语前端来自 EX 桌宠，使用 [Open JTalk](https://open-jtalk.sourceforge.net/)。标注工具使用 [Qt 5](https://www.qt.io/) 和 [FFmpeg](https://ffmpeg.org/)。它们各自的许可和署名要求继续适用。

仓库只提供源码与文档。模型、词典、音频、标注数据、角色素材和第三方二进制文件均需另行准备。代码许可不授予这些资源的使用或分发权。
