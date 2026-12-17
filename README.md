<div align="center">

# JP-Lite

**一份 197 MB 的日语语音底座，再加一个声音，只需 3.51 MB。**

基于 Style-Bert-VITS2 JP-Extra 的轻量日语语音合成工具箱

Windows x64　·　C++17 / Qt 5　·　CPU 离线推理　·　LoRA 训练

[性能实测](#性能实测) · [语音标注器](#语音标注器) · [训练流程](#训练流程) · [构建指南](docs/setup.md) · [AGPL-3.0](LICENSE)

</div>

JP-Lite 把日语文本编码器和声学模型放进共享底座，把每个角色的 LoRA、说话人嵌入和风格参数保存在独立文件里。按本次 Rank 4 实测大小计算，**10 个声音合计约 232 MB 权重**，还不到原版单角色权重的三成。

推理端用 C++ 实现，自动选择 SSE2、AVX2 或 AVX-512。合成时只用 CPU，输出 44.1 kHz 单声道 WAV，无需启动 Python 或加载 CUDA。

## 性能实测

在同一台 Ryzen 7 7745HX 上，将 JP-Lite 与 [EX 桌宠](https://github.com/bilibilifcc/ex-pet) 原版 JP-Extra C++ 推理引擎进行对照。两端使用同一角色、相同日语前端、8 线程和 AVX-512。短、中、长句各测 3 次。

| 指标 | 原版 JP-Extra | JP-Lite |
|---|---:|---:|
| 单角色所需权重 | 868.22 MB | **200.57 MB**，含底座和一个角色 |
| 底座参数规模¹ | 3.65 亿 | **1.80 亿** |
| BERT 阶段中位耗时 | 479 ms | **68 ms** |



**参数减半，单角色权重缩小 76.9%。** 日语文本编码器从 22 层精简到 7 层，配合 3 个蒸馏模块和分组 4 位量化。声学部分保留 JP-Extra 的生成结构，主要卷积权重使用 FP16。

**整句合成速度达到原版的 2.17 倍。** 同一轮测试中，原版 JP-Extra、优化前 JP-Lite 和当前 JP-Lite 的整句中位耗时分别为 3.05、3.57 和 1.40 秒。计时包含进程启动、日语前端、完整底座校验和声码器。优化前后 9 次对照输出的 PCM 逐字节一致。

**四分钟录音能学到多少？** 在另一个角色的试训中，我们用 4 分 11 秒的真实录音，45 句训练、5 句验证。四句新台词的声纹特征更接近目标角色（0.777），与对照角色的相似度为 0.434。试听时能听出角色音色，五句验证台词的合成时长都比原声短。声纹分数只衡量音色接近程度，不能当作音质评分或还原百分比。

[查看测试条件和逐句结果](docs/benchmark.md) · [查看原始数据](benchmarks/windows-x64.json) · [复测脚本](benchmarks/compare.py)

## 语音标注器

把录音文件夹拖进 **JP-Extra 标注器**，一边听、一边裁、一边写台词。已有同名的 UTF-8 文本或 `esd.list` 时，可以直接接着校对。

![JP-Lite 标注器，左侧选择录音，右侧显示可裁切波形、日语台词和风格](docs/labeler.png)

| 操作 | 用法 |
|---|---|
| 试听与裁切 | 按 **F5** 播放或停止，拖动波形选择保留区间 |
| 连续标注 | 输入日语原文，按 **Enter** 下一条，**Ctrl + ← / →** 前后切换 |
| 整理素材 | 按文件名或台词搜索，筛选待标条目，跳过噪声和多人重叠的录音 |
| 导出数据集 | 自动生成 `raw/风格/*.wav` 和 `esd.list`，保留原文件 |

标注进度保存在本机。标注器可以独立构建和使用，无需模型、训练环境或显卡。[只构建标注器](docs/setup.md#1-编译标注器)

## 训练流程

**标注录音 → 训练角色 LoRA → 试听新台词**

1. **准备录音。** 每个文件一句日语台词，建议 2–14 秒。样本少时先统一使用 `Normal` 风格。标注完成后导出到新目录。
2. **开始训练。** 配好共享底座和 JP-Extra 训练环境后，把导出的文件夹拖到 `Train.cmd`。默认 Rank 4、500 步，保留验证损失最低的权重。
3. **试听与使用。** 打开 `voices` 下新建的角色目录。听 `sample.wav`，检查 `run.json` 的数据划分，再用 `voice.safetensors` 合成自己的台词。

也可以在 PowerShell 中指定训练参数。将推理命令里的角色路径换成实际输出路径，使用新的 WAV 文件名。

~~~powershell
.\Train.cmd .\datasets\Haru --rank 4 --steps 500 --style Normal
.\runtime\speak.exe .\voices\Haru_20260101_120000\voice.safetensors "おかえりなさい。" hello.wav
~~~

训练使用真实录音和压缩文本特征，冻结原始 JP-Extra G_0，更新 LoRA、说话人嵌入与风格投影。本次 Rank 4 试训更新约 91.7 万个参数。每份角色文件导出一种推理风格，只能加载到匹配的 JP-Lite 底座上。

> **首次使用**　仓库提供源码和文档。模型、词典、录音、标注和编译产物需另行准备。角色训练需要上游 G_0、PyTorch 和 CUDA，首次重建共享底座还需要 EX 桌宠原生版的完整语音资源。详见 [Windows 构建与训练指南](docs/setup.md)。

## 致谢与许可

JP-Lite 源自 [EX 桌宠](https://github.com/bilibilifcc/ex-pet)，基于 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) 的 JP-Extra 架构，使用 [Open JTalk](https://open-jtalk.sourceforge.net/)、[Qt](https://www.qt.io/) 和 [FFmpeg](https://ffmpeg.org/)。

源码采用 [GNU AGPL-3.0](LICENSE)。请使用有权处理的录音和权重。模型、声音素材与第三方依赖的许可见 [第三方资源说明](NOTICE.md)。
