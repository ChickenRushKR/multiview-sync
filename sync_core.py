import subprocess, shutil
import numpy as np
from pathlib import Path
from typing import Callable
from scipy.signal import correlate, correlation_lags
import soundfile as sf

SR        = 8000
CLAP_SKIP = 0.3
_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def _extract_audio(video: Path, audio: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SR), "-f", "wav", str(audio)],
        capture_output=True, check=True,
    )


def _load_audio(path: Path) -> np.ndarray:
    y, _ = sf.read(str(path), dtype="float32")
    return y.mean(axis=1) if y.ndim > 1 else y


def _compute_offset(ref: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    r = ref   / (np.max(np.abs(ref))   + 1e-10)
    o = other / (np.max(np.abs(other)) + 1e-10)
    corr = correlate(r, o, mode="full", method="fft")
    lags = correlation_lags(len(r), len(o), mode="full")
    peak = int(np.argmax(corr))
    offset = lags[peak] / SR
    conf = float(corr[peak]) / (np.std(corr) * len(r) ** 0.5 + 1e-10)
    return offset, conf


def _find_clap(audio: np.ndarray) -> float:
    import librosa
    skip = int(CLAP_SKIP * SR)
    y = audio[skip:]
    env = librosa.onset.onset_strength(y=y, sr=SR, aggregate=np.median)
    delta = float(np.percentile(env, 80))
    onsets = librosa.onset.onset_detect(
        onset_envelope=env, sr=SR, units="time",
        backtrack=True, pre_max=3, post_max=3,
        pre_avg=5, post_avg=5, delta=delta, wait=10,
    )
    if len(onsets):
        return float(onsets[0]) + CLAP_SKIP
    return int(np.argmax(np.abs(y))) / SR + CLAP_SKIP


def _ffmpeg_trim(src: Path, dst: Path, start: float, end: float | None = None) -> None:
    cmd = ["ffmpeg", "-y", "-ss", f"{start:.6f}", "-i", str(src)]
    if end is not None:
        cmd += ["-t", f"{end - start:.6f}"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k",
            "-avoid_negative_ts", "make_zero", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True)


def run_sync(session_dir: Path, cb: Callable[[str], None]) -> list[str]:
    input_dir  = session_dir / "input"
    synced_dir = session_dir / "synced"
    temp_dir   = session_dir / "_temp"
    synced_dir.mkdir(exist_ok=True)
    temp_dir.mkdir(exist_ok=True)

    videos = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in _VIDEO_EXT)
    if not videos:
        raise ValueError("업로드된 영상이 없습니다")
    cb(f"영상 {len(videos)}개 감지됨")

    # 오디오 추출
    audios: list[np.ndarray] = []
    for v in videos:
        cb(f"오디오 추출: {v.name}")
        ap = temp_dir / (v.stem + ".wav")
        _extract_audio(v, ap)
        y = _load_audio(ap)
        audios.append(y)
        cb(f"  → {len(y)/SR:.1f}s")

    # 크로스-코릴레이션 (기준: 첫 번째 영상)
    cb("크로스-코릴레이션 계산 중...")
    offsets = [0.0]
    for i in range(1, len(videos)):
        off, conf = _compute_offset(audios[0], audios[i])
        offsets.append(off)
        cb(f"  {videos[i].name}: 기준 대비 {off:+.3f}s  (신뢰도 {conf:.1f})")

    # 싱크 오프셋 계산
    sync_trims = [max(offsets) - o for o in offsets]

    # 박수 시점 탐지 (가장 먼저 잘리는 카메라 = 가장 늦게 시작한 카메라)
    ref_idx = int(np.argmin(sync_trims))
    clap = _find_clap(audios[ref_idx])
    cb(f"박수 시점: {videos[ref_idx].name} → {clap:.3f}s")

    # 최종 트리밍 = 싱크 오프셋 + 박수 시점
    trims = [st + clap for st in sync_trims]
    output: list[str] = []
    for v, t in zip(videos, trims):
        name = v.stem + "_synced.mp4"
        cb(f"트리밍: {v.name}  ({t:.3f}s~)")
        _ffmpeg_trim(v, synced_dir / name, t)
        output.append(name)
        cb(f"  ✓ {name}")

    shutil.rmtree(temp_dir)
    cb("✓ 싱크 완료!")
    return output


def run_crop(session_dir: Path, start: float, end: float, cb: Callable[[str], None]) -> list[str]:
    synced_dir  = session_dir / "synced"
    cropped_dir = session_dir / "cropped"
    cropped_dir.mkdir(exist_ok=True)

    videos = sorted(synced_dir.glob("*.mp4"))
    if not videos:
        raise ValueError("싱크된 영상이 없습니다")

    cb(f"크롭 구간: {start:.2f}s ~ {end:.2f}s")
    output: list[str] = []
    for v in videos:
        name = v.stem.replace("_synced", "") + "_cropped.mp4"
        cb(f"크롭: {v.name}")
        _ffmpeg_trim(v, cropped_dir / name, start, end)
        output.append(name)
        cb(f"  ✓ {name}")

    cb("✓ 크롭 완료!")
    return output
