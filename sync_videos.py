"""
멀티뷰 영상 싱크 스크립트 v2
오디오 크로스-코릴레이션으로 정밀 싱크 (박수 + 음악 전체 파형 활용)
"""

import subprocess
import shutil
import numpy as np
from pathlib import Path
from scipy.signal import correlate, correlation_lags
import soundfile as sf

VIDEO_DIR  = Path(__file__).parent
OUTPUT_DIR = VIDEO_DIR / "synced"
TEMP_DIR   = VIDEO_DIR / "_temp_audio"
SR         = 8000   # 다운샘플 (싱크 정밀도 충분, 속도 빠름)
CLAP_SKIP  = 0.3    # 카메라 시작 노이즈 무시 구간(초)


def extract_audio(video_path: Path, audio_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-vn", "-ac", "1", "-ar", str(SR),
         "-f", "wav", str(audio_path)],
        capture_output=True, check=True,
    )


def load_audio(path: Path) -> np.ndarray:
    y, _ = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y


def compute_offset(ref: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    """
    ref, other 두 오디오의 시작 시점 차이를 반환.
    offset > 0: other가 ref보다 offset 초 늦게 시작
    offset < 0: other가 ref보다 |offset| 초 일찍 시작
    confidence: 0~1 (상관계수 피크 강도)
    """
    ref_n   = ref   / (np.max(np.abs(ref))   + 1e-10)
    other_n = other / (np.max(np.abs(other)) + 1e-10)

    corr = correlate(ref_n, other_n, mode="full", method="fft")
    lags = correlation_lags(len(ref_n), len(other_n), mode="full")

    peak_idx  = int(np.argmax(corr))
    offset_s  = lags[peak_idx] / SR

    # 신뢰도: 피크값 / 전체 표준편차
    confidence = float(corr[peak_idx]) / (np.std(corr) * len(ref_n) ** 0.5 + 1e-10)
    return offset_s, confidence


def find_clap_in_reference(audio: np.ndarray) -> float:
    """기준 카메라(Cam01) 오디오에서 박수(첫 강한 onset) 시점 반환"""
    import librosa
    skip = int(CLAP_SKIP * SR)
    y = audio[skip:]
    onset_env = librosa.onset.onset_strength(y=y, sr=SR, aggregate=np.median)
    delta = float(np.percentile(onset_env, 80))
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=SR, units="time",
        backtrack=True, pre_max=3, post_max=3,
        pre_avg=5, post_avg=5, delta=delta, wait=10,
    )
    if len(onsets) > 0:
        return float(onsets[0]) + CLAP_SKIP
    # fallback: 진폭 피크
    return int(np.argmax(np.abs(y))) / SR + CLAP_SKIP


def trim_video(src: Path, dst: Path, start_sec: float) -> None:
    subprocess.run(
        ["ffmpeg", "-y",
         "-ss", f"{start_sec:.6f}",
         "-i", str(src),
         "-c:v", "libx264", "-crf", "18", "-preset", "fast",
         "-c:a", "aac", "-b:a", "192k",
         "-avoid_negative_ts", "make_zero",
         str(dst)],
        check=True, capture_output=True,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    TEMP_DIR.mkdir(exist_ok=True)

    videos = sorted(VIDEO_DIR.glob("Cam*.MP4"))
    print(f"=== 오디오 추출 ({len(videos)}개) ===")
    audios: list[np.ndarray] = []
    for v in videos:
        ap = TEMP_DIR / (v.stem + ".wav")
        extract_audio(v, ap)
        y = load_audio(ap)
        audios.append(y)
        print(f"  {v.name}: {len(y)/SR:.2f}s")

    # Cam01을 기준(reference)으로 나머지와 크로스-코릴레이션
    ref_name = videos[0].name
    print(f"\n=== 크로스-코릴레이션 (기준: {ref_name}) ===")
    offsets = [0.0]
    for i in range(1, len(videos)):
        offset, conf = compute_offset(audios[0], audios[i])
        offsets.append(offset)
        direction = "늦게" if offset > 0 else "일찍"
        print(f"  {videos[i].name}: {ref_name} 대비 {abs(offset):.4f}s {direction} 시작  (신뢰도 {conf:.1f})")

    # ① 싱크 오프셋: 가장 늦게 시작한 카메라 기준
    sync_start = max(offsets)
    sync_trims = [sync_start - off for off in offsets]

    # ② 박수 시점: 기준 카메라(Cam01, trim=0) 오디오에서 탐지
    ref_idx = sync_trims.index(0.0) if 0.0 in sync_trims else int(np.argmin(sync_trims))
    clap_time = find_clap_in_reference(audios[ref_idx])
    print(f"\n  기준 카메라 박수 시점: {videos[ref_idx].name} → {clap_time:.4f}s")

    # ③ 최종 트리밍 = 싱크 오프셋 + 박수 시점
    trims = [st + clap_time for st in sync_trims]

    print(f"\n=== 최종 트리밍 오프셋 (싱크 + 박수 기준) ===")
    for v, t in zip(videos, trims):
        print(f"  {v.name}: {t:.4f}s 부터")

    print(f"\n=== 영상 트리밍 → {OUTPUT_DIR} ===")
    for v, t in zip(videos, trims):
        out = OUTPUT_DIR / (v.stem + "_synced.MP4")
        print(f"  {v.name}...", end=" ", flush=True)
        trim_video(v, out, t)
        print("완료")

    shutil.rmtree(TEMP_DIR)
    print(f"\n싱크 완료! → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
