"""Build both editions from the bundled silent plate. Run from any directory."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "output"
PLATE = ROOT / "assets" / "plate.mp4"
SOUND = WORK / "sfx.wav"
N = 902
FPS = 60
SIZE = (3840, 2160)


def run(*args):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=WORK, check=True)


def check_plate():
    import cv2 as cv

    if not PLATE.is_file():
        raise SystemExit(f"Missing source clip: {PLATE}")
    cap = cv.VideoCapture(str(PLATE))
    try:
        props = tuple(
            round(cap.get(p))
            for p in (
                cv.CAP_PROP_FRAME_WIDTH,
                cv.CAP_PROP_FRAME_HEIGHT,
                cv.CAP_PROP_FRAME_COUNT,
                cv.CAP_PROP_FPS,
            )
        )
        if props != (*SIZE, N, FPS):
            raise SystemExit(
                f"Expected 3840x2160, 902 frames at 60 fps. OpenCV found {props}. Check HEVC support."
            )
        ok, first = cap.read()
        if not ok:
            raise SystemExit("Could not decode the input video.")
        (WORK / "keys").mkdir(exist_ok=True)
        encoded, jpeg = cv.imencode(".jpg", first, [cv.IMWRITE_JPEG_QUALITY, 97])
        if not encoded:
            raise OSError("Could not encode reference frame.")
        (WORK / "keys/0.jpg").write_bytes(jpeg.tobytes())
    finally:
        cap.release()


def prepare(args):
    check_plate()
    if args.retrack:
        run("track.py")
        run("fit.py")
        run("motion.py")
    if args.rebuild or not all((WORK / f).is_file() for f in ("disk.png", "runes.png")):
        run("etch.py")
    if args.rebuild or args.retrack or not SOUND.exists():
        run("sound.py")
    if args.edition == 2:
        cache = WORK / "revision"
        expected = [cache / f"pass{k}.npy" for k in range(9)]
        expected += [
            cache / f"pass{k}_{j}.npy" for k in range(1, 9) for j in range(2, 7)
        ]
        if args.rebuild or not all(p.is_file() for p in expected):
            run("revision/form.py", "motion")
            run("revision/paint.py", "motion")
    else:
        expected = [
            WORK / "fruit" / f"{k}_{j}.png" for k in range(1, 11) for j in range(1, 9)
        ]
        if args.rebuild or not all(
            p.is_file() for p in expected + [WORK / "fruit/0_8.png"]
        ):
            run("fruit.py", "all")


def encoder_flags(name):
    if name == "cpu":
        return ["-c:v", "libx264", "-preset", "fast", "-crf", "17"]
    return [
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p6",
        "-tune",
        "hq",
        "-rc",
        "vbr",
        "-cq",
        "16",
        "-b:v",
        "0",
        "-maxrate",
        "100M",
        "-bufsize",
        "128M",
        "-g",
        "120",
        "-bf",
        "3",
        "-rc-lookahead",
        "28",
        "-spatial-aq",
        "1",
        "-aq-strength",
        "7",
    ]


def render(args):
    import cv2 as cv
    import numpy as np

    os.chdir(WORK)
    sys.path.insert(0, str(WORK))
    if args.edition == 2:
        from comp2 import frame
    else:
        from comp import frame
    OUT.mkdir(exist_ok=True)
    reader = cv.VideoCapture(str(PLATE))
    try:
        if args.frame is not None:
            reader.set(cv.CAP_PROP_POS_FRAMES, args.frame)
            ok, plate = reader.read()
            if not ok:
                raise RuntimeError("Could not read requested frame.")
            pixels = np.frombuffer(frame(args.frame, plate), np.uint8).reshape(
                2160, 3840, 3
            )
            still = OUT / f"v{args.edition}-{args.frame:03}.png"
            ok, image = cv.imencode(".png", pixels[:, :, ::-1])
            if not ok:
                raise OSError(f"Failed to write {still}")
            still.write_bytes(image.tobytes())
            print(still)
            return
        dest = OUT / f"apple-v{args.edition}-{args.height}p60.mp4"
        # Keep any previous successful output until encoding has fully finished.
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            video = Path(tmp) / "encoded.mp4"
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "3840x2160",
                "-framerate",
                "60",
                "-i",
                "pipe:0",
                "-i",
                str(SOUND),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-vf",
                f"scale=-2:{args.height}:in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd,format=yuv420p",
                *encoder_flags(args.encoder),
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-c:a",
                "aac",
                "-b:a",
                "320k",
                "-movflags",
                "+faststart",
                str(video),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
                try:
                    for i in range(N):
                        ok, plate = reader.read()
                        if not ok:
                            raise RuntimeError(f"Unexpected end of input at frame {i}.")
                        writer.stdin.write(frame(i, plate))
                        if (i + 1) % 60 == 0 or i == N - 1:
                            print(f"{i + 1}/{N}", flush=True)
                finally:
                    writer.stdin.close()
                if writer.wait():
                    raise RuntimeError(
                        "FFmpeg failed. Try --encoder cpu if NVENC is unavailable."
                    )
            video.replace(dest)
            print(dest)
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition", type=int, choices=(1, 2), default=2)
    parser.add_argument("--height", type=int, choices=(1080, 2160), default=1080)
    parser.add_argument("--encoder", choices=("cpu", "nvenc"), default="cpu")
    parser.add_argument(
        "--frame", type=int, help="Only render this zero-based frame as a 4K PNG"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild fruit, disk textures and sound"
    )
    parser.add_argument(
        "--retrack",
        action="store_true",
        help="Recompute the bundled tracking data with MediaPipe",
    )
    args = parser.parse_args()
    if args.frame is not None and not 0 <= args.frame < N:
        parser.error("--frame must be between 0 and 901")
    if args.frame is None and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg and add it to PATH.")
    prepare(args)
    render(args)


if __name__ == "__main__":
    main()
