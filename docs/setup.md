# JP-Lite · Windows 构建与训练

源码仓库不附带模型、词典、录音和第三方可执行文件。只做标注时完成第 1 节即可。拿到兼容的完整 runtime 目录和角色文件后，可直接跳到第 4 节试听。

## 1. 编译标注器

测试环境为 Windows x64、Visual Studio 2019 Build Tools（MSVC v142）、CMake 3.22+、conda 版 Qt 5.15.2 和独立 FFmpeg 7.1。以下命令在仓库根目录的 PowerShell 运行，路径为示例。

~~~powershell
$env:QT_ROOT = 'C:\deps\qt\Library'
$env:FFMPEG = 'C:\deps\ffmpeg.exe'
cmake -S labeler -B cache/labeler -A x64 "-DFFMPEG=$env:FFMPEG"
cmake --build cache/labeler --config Release
cmake --install cache/labeler --config Release --prefix bin/JPLabeler
.\StartLabeler.cmd
~~~

当前 CMake 使用带 `_conda` 后缀的 Qt 库。请检查 `$env:QT_ROOT\lib\Qt5Core_conda.lib` 以及 bin 目录下的 ICU 73、OpenSSL 3、zlib、zstd、libpng16、libjpeg 等 DLL。Qt 官方安装器的文件布局不同。安装步骤会把 Qt 插件、运行库和 FFmpeg 复制到标注器目录。

[标注操作说明](../labeler/README.md) · [查看标注器截图](labeler.png)

## 2. 编译推理端并准备外部资源

如需同时构建两个程序，请接着使用第 1 节定义的 Qt 和 FFmpeg 路径。设置 `VOICE_HOME` 指向已配置完整日语语音资源的 [EX 桌宠](https://github.com/bilibilifcc/ex-pet) Windows 原生版目录。仅有不含模型的安装包无法重建底座。

~~~powershell
$env:VOICE_HOME = 'C:\deps\ex-pet-native-win-x64'
cmake -S . -B cache/build -A x64
cmake --build cache/build --config Release --parallel 3
cmake --install cache/build --config Release --prefix bin/JPLabeler
.\engine\stage.ps1
~~~

- `stage.ps1` 从 `VOICE_HOME/bin` 复制 frontend.exe、Qt 和运行库，从 `VOICE_HOME/voice/dict` 和 `VOICE_HOME/licenses` 复制词典和许可，再放入新编译的 voice.exe 与 speak.exe。
- 需要另行准备配套的 JP-Lite 共享权重与索引。在 runtime 内应有 model.bin、base.json、index.txt、vocab.txt。下一节介绍从原版资源重建的方法。
- 如果只缺原版资源，仍可独立编译和使用标注器。请勿将原版 model.bin 与 JP-Lite 的 index.txt 混用。

## 3. 训练环境与共享底座

离线训练使用 [Style-Bert-VITS2 JP-Extra](https://github.com/litagin02/Style-Bert-VITS2/tree/66de777e06392c0f313600be03c43ef96658b244) 的 Python 环境。已测试 PyTorch 2.3.1+cu118、NumPy、SciPy、safetensors 和上游依赖。训练默认使用 CUDA。需要上游源码、configs/config_jp_extra.json 和 pretrained_jp_extra/G_0.safetensors。

~~~powershell
$env:SBV2_ROOT = 'C:\deps\Style-Bert-VITS2'
$env:VOICE_PYTHON = 'C:\envs\sbv2\python.exe'
~~~

要从资源管理器运行，可将相同的值写进项目根目录的 `Train.local.cmd`。此文件不进 Git。

~~~bat
set "VOICE_PYTHON=C:\envs\sbv2\python.exe"
set "SBV2_ROOT=C:\deps\Style-Bert-VITS2"
~~~

**已有配套底座时跳过以下两条命令。** 如果首次制作底座，请先完成第 2 节，并确认 `VOICE_HOME/voice` 包含原生版的完整文本模型与索引（model.bin、index.txt、vocab.txt、LICENSE）。仅有上游 G_0 文件不够。重建前备份既有 runtime 与 cache/data/adapter7.pt，避免旧角色因底座变化无法加载。

~~~powershell
& $env:VOICE_PYTHON engine/shared.py
& $env:VOICE_PYTHON engine/build_base.py
~~~

第一步使用合成文本训练共享投影，默认 57,344 条文本、12 轮，产生约 2.6 GB 可再生成的 prefix7.pt。第二步将投影、量化文本编码器及 G_0 声学权重打包，记录 SHA-256。此过程只需对同一底座做一次。它不使用角色录音。

## 4. 训练角色和试听

为每位说话人单独建立数据集。一个文件一条日语台词，44.1 kHz、单声道、PCM16，单条 0.5–20 秒，建议 2–14 秒。至少需要 3 个不同文件和可留作验证的重复风格。小样本可先使用 Normal。

~~~text
datasets/Haru/
  esd.list
  raw/Normal/001.wav
  raw/Normal/002.wav
  raw/Normal/003.wav
~~~

esd.list 使用 UTF-8，每行填写相对 raw 的路径、说话人、语言和台词。示例为 `Normal/001.wav|Haru|JP|おはようございます。`。不要在字段里加入换行或竖线。

~~~powershell
.\Train.cmd .\datasets\Haru --steps 500 --rank 4 --style Normal
~~~

可选 Rank 为 2、4、8、16。默认保留验证损失最低的权重。省略 `--style` 时使用训练集中出现次数最多的风格。每份权重导出一种推理风格，包含 LoRA、说话人嵌入和选定的风格偏置。

输出目录为 `voices/Haru_年月日_时分秒`，包括 voice.safetensors、run.json 和 sample.wav。把下面示例里的路径换成实际文件，输出 WAV 需要使用新文件名。

~~~powershell
$role = 'voices\Haru_20260101_120000\voice.safetensors'
.\runtime\speak.exe $role 'おかえりなさい。' hello.wav
~~~

如果 PowerShell 的日语输入不便，可将第二个参数换为 UTF-8 的 .txt 文件。推理使用 CPU，不需要 Python。验证角色文件可在训练环境执行 `& $env:VOICE_PYTHON engine/test_role.py $role`，检查底座匹配、张量形状、合成结果和禁用 LoRA 后的输出变化。

请分别备份原始音频、sessions、导出数据集、runtime 和 voices。更换电脑时必须带上角色训练时对应的共享底座。
