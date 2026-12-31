# Reproduce the shot

The public plate is a 902-frame, 60 fps HEVC recording with the monitor masked and the microphone track removed. It is calibrated to the bundled landmark and affine tracks. The default render needs no download after installing the dependencies.

Use Python 3.11, a driver exposing OpenGL 4.3 and FFmpeg with libx264 and AAC. Windows is the tested platform. The CPU encoder still requires OpenGL for rendering.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe render.py --frame 168
.\.venv\Scripts\python.exe render.py
```

The first run precomputes masks and material passes. Allow about 2 GB of free space. The outputs are `output/v2-168.png` and `output/apple-v2-1080p60.mp4`. Each successful run replaces the previous output of the same name.

- Use `--height 2160 --encoder nvenc` for 4K export on compatible NVIDIA hardware.
- Use `--edition 1` for the first implementation, which uses procedural shading.
- Use `--rebuild` after changing the bite geometry, timing, artwork or audio.
- Install `requirements-track.txt` and run with `--retrack` only to recompute the included tracks. This updates local tracking files and sound.
- Run `python -m unittest discover -s tests -v` to check the provided assets and the forward/reverse timing without rendering.

## How the effect works

The palm ellipse and wrist band use separate transforms, occlusion and glow. Each forward turn has eight bite cues. The reverse pass uses the same bite states and subframes in reverse order. The second edition traces the remaining fruit in a 400³ volume and combines the cut surfaces with the live skin, projected texture detail and a changing desk shadow. The only audio is the generated stereo mix.

This is a shot-specific compositor. Another shot requires new masks, tracking regions, plate crop, camera calibration, timing and projected centers. See [the file guide](../README.md) and [media credits](../NOTICE.md).
