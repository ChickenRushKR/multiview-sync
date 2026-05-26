# 🎬 Multiview Sync

멀티캠 영상을 오디오 크로스-코릴레이션으로 자동 싱크하고, 브라우저에서 동시 재생·크롭·다운로드까지 처리하는 웹 서비스입니다.

## 기능

- **자동 싱크** — 여러 카메라 영상의 오디오를 크로스-코릴레이션으로 비교해 프레임 단위로 싱크
- **박수 시점 감지** — librosa onset detection으로 시작 기준점(박수) 자동 탐지
- **실시간 진행 표시** — SSE(Server-Sent Events)로 처리 단계 스트리밍
- **동시 재생** — 싱크된 영상을 공유 스크러버로 동시에 재생/탐색
- **구간 크롭** — 참조 카메라를 보면서 타임라인으로 시작/종료 지점 설정 후 전체 크롭
- **다운로드** — 싱크·크롭 결과 개별 또는 일괄 다운로드

## 요구사항

- Python 3.10+
- ffmpeg (PATH에 등록 필요)

## 설치

```bash
git clone https://github.com/ChickenRushKR/multiview-sync.git
cd multiview-sync

pip install fastapi uvicorn python-multipart scipy soundfile librosa numpy
```

### ffmpeg 설치

**Ubuntu / Debian**
```bash
sudo apt update && sudo apt install ffmpeg
```

**macOS**
```bash
brew install ffmpeg
```

**Windows**
```
winget install ffmpeg
```

## 실행

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

브라우저에서 `http://localhost:8000` 접속

외부 접속을 허용하려면 방화벽에서 8000 포트를 열어야 합니다.

## 사용 방법

1. **업로드** — MP4/MOV/AVI/MKV 파일을 드래그하거나 클릭해서 선택
2. **싱크 시작** — 처리 완료 후 싱크된 영상이 하단에 표시됨
3. **동시 재생** — 공유 스크러버로 모든 영상을 동시에 재생/탐색
4. **크롭** — 참조 카메라를 재생하며 타임라인에서 시작·종료 지점 설정 → 크롭 적용
5. **다운로드** — 개별 또는 전체 다운로드

## 구조

```
multiview-sync/
├── app.py          # FastAPI 서버 (업로드·싱크·크롭·영상 서빙)
├── sync_core.py    # 싱크/크롭 핵심 로직
├── sync_videos.py  # CLI 버전 (독립 실행 가능)
└── static/
    └── index.html  # 프론트엔드 (vanilla JS)
```

## API

| 엔드포인트 | 설명 |
|---|---|
| `POST /api/upload` | 영상 업로드 → `session_id` 반환 |
| `GET /api/sync/{sid}` | 싱크 실행 (SSE 스트림) |
| `POST /api/crop/{sid}` | 구간 크롭 `{start, end}` (SSE 스트림) |
| `GET /api/videos/{sid}/{type}/{filename}` | 영상 스트리밍 (Range 요청 지원) |
| `GET /api/download/{sid}/{type}/{filename}` | 파일 다운로드 |
