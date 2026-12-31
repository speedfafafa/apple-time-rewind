# Apple Time Rewind · 苹果时间回溯

手向右转，桌上的苹果被一口口啃到只剩果核。手转回来，果肉和果皮沿原来的咬痕长回去。整个镜头持续 15.03 秒，包含两次往返。

![手掌与手腕的绿色法环，桌面上的苹果已变成果核](docs/cover.jpg)

[下载成片与发布包](https://github.com/speedfafafa/apple-time-rewind/releases) · [查看两版苹果特写](docs/comparison.jpg) · [查看法环纹样](docs/glyph.jpg) · [素材来源](NOTICE.md)

**Python 3.11 · OpenGL 4.3 · 3840 × 2160 · 60 fps · 48 kHz 立体声**

This shot-specific VFX project combines tracked palm and wrist rings, reversible volumetric apple bites and procedural stereo sound. A silent 4K plate, motion tracks, artwork and material maps are included. Run `python render.py --frame 168` for a still, or `python render.py` for the default 1080p video. [English setup and pipeline](docs/README.en.md)

## 先渲染一帧

在 Windows 上准备 Python 3.11 和支持 OpenGL 4.3 的显卡驱动。导出视频还需要在 PATH 中提供带有 libx264 和 AAC 的 FFmpeg。示例命令在 PowerShell 中执行，无需激活虚拟环境。

```powershell
git clone https://github.com/speedfafafa/apple-time-rewind.git
cd apple-time-rewind
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe render.py --frame 168
```

打开 `output/v2-168.png` 看第一轮转到果核的瞬间。首次运行会计算苹果在各阶段的深度、受光与遮罩，建议留出 2 GB 可用空间。之后重用缓存，安装依赖后可离线渲染。

## 导出视频

| 用途 | 命令 |
| --- | --- |
| 默认第二版，1080p | `.\.venv\Scripts\python.exe render.py` |
| NVIDIA 硬件编码，4K | `.\.venv\Scripts\python.exe render.py --height 2160 --encoder nvenc` |
| 对照第一版的纯程序化果肉 | `.\.venv\Scripts\python.exe render.py --edition 1` |
| 修改咬痕、法环或声音后重新生成 | `.\.venv\Scripts\python.exe render.py --rebuild` |
| 检查时序、轨迹、样片和材质 | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` |

成片写入 `output/apple-v2-1080p60.mp4` 等文件。同名文件在新渲染成功后替换。默认由 CPU 编码，画面合成仍需要 OpenGL。视频只使用项目生成的立体声音效。仓库中的样片已遮盖显示器内容、移除现场声音并重新压缩，因此和原始拍摄文件存在细微差异。

## 两版苹果

![相同帧号的苹果局部，初版在上，第二版在下](docs/comparison.jpg)

第一版通过几何切口和程序纹理构造果肉。第二版在 400³ 体素中计算带齿痕的切口，用不同方向的采样估计遮挡，再把实拍纹理投影到新切面。原片中未被咬到的部分保留每一帧的反光。每轮有八个咬合节点，复原时共用同一组中间帧。

## 从哪里修改

| 文件 | 功能 |
| --- | --- |
| [work/motion.py](work/motion.py) | `beat` 控制四段动作的帧号，`action` 决定当前咬痕与过渡阶段 |
| [work/etch.py](work/etch.py) · [work/spell.frag](work/spell.frag) | 绘制法阵与腕带，按手掌和手腕位置旋转并处理遮挡 |
| [work/revision/form.py](work/revision/form.py) · [density.glsl](work/revision/density.glsl) | 设置每一口的角度、宽度、深度和撕裂方向 |
| [light.frag](work/revision/light.frag) · [paint.py](work/revision/paint.py) | 计算凹面光照、果肉、果核、桌面和接触阴影 |
| [work/comp2.py](work/comp2.py) · [grade.frag](work/revision/grade.frag) | 逐帧对位、法环泛光、景深和调色 |
| [work/sound.py](work/sound.py) | 合成低频、摩擦、脆响及倒放音效 |

### 更换镜头或重算轨迹

本工程针对随附样片标定，内置 902 帧的苹果和手部轨迹。仅渲染无需 MediaPipe。如要重算，可安装 `requirements-track.txt` 并执行 `render.py --retrack`。该操作会更新工作目录的跟踪数组和声音。

使用自己的镜头时，需同步调整 `track.py` 和 `fit.py` 的搜索区域、`apple.png` 的首帧裁样、`motion.py` 的手势及时间轴、两版着色器中的中心坐标和 `render.py` 的规格检查。只替换视频文件无法自动适配不同的构图。

## 许可

代码、自制法环、跟踪数据、原创音效和作者对样片的原创贡献采用 [MIT 许可](LICENSE)。第二版使用的第三方纹理保留原素材条款，详见 [NOTICE.md](NOTICE.md)。仓库不包含电影片段、电影参考图或电影配乐。
