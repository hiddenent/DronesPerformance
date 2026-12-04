# Qwen3-TTS → MP3 변환기 (오픈소스 · 로컬 실행)

텍스트를 붙여넣거나 문서(TXT·MD·SRT·CSV·DOCX·PDF)를 올리면 **오픈소스 Qwen3-TTS 모델(Apache-2.0)** 로
내 컴퓨터에서 음성을 합성해 하나의 MP3 파일로 내려받는 웹앱입니다.
**API 키, 회원가입, 사용료가 필요 없습니다.** 모델은 처음 실행할 때 한 번 내려받고, 그다음부터는 인터넷 없이도 동작합니다.

## 파일

| 파일 | 설명 |
|---|---|
| `index.html` | 웹 화면 (HTML·CSS·JS 한 파일) |
| `server.py` | Qwen3-TTS 모델을 불러와 음성을 합성하는 로컬 서버 |
| `vendor/lame.min.js` | 브라우저에서 MP3로 인코딩하는 [lamejs](https://github.com/zhuker/lamejs) (LGPL). 인터넷 없이도 MP3 생성 가능 |

## 설치 · 실행

Python 3.9 이상에서:

```bash
pip install -U qwen-tts
```

```bash
python3 server.py
```

브라우저에서 **http://127.0.0.1:8000** 을 엽니다. 처음에는 모델을 내려받느라 몇 분 걸리며, 진행 상황은 터미널에 표시됩니다.

- NVIDIA GPU를 쓰려면 CUDA용 PyTorch가 설치되어 있어야 합니다. `pip install flash-attn`을 추가하면 더 빨라지고 메모리를 덜 씁니다(자동 감지).
- GPU가 없어도 CPU로 동작하지만 느립니다. CPU에서는 자동으로 가벼운 0.6B 모델을 씁니다.

## 모델 고르기

`--model`로 바꿀 수 있습니다. 화면은 모델 종류에 맞춰 자동으로 바뀝니다.

| 모델 | 기능 | 화면 |
|---|---|---|
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (GPU 기본값) | 기본 목소리 9종 + 말투 지시 | 목소리 선택 (한국어: **Sohee**), 말투 지시문 |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (CPU 기본값) | 기본 목소리 9종 (가벼움) | 목소리 선택 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 목소리를 글로 설명해서 만들기 | 목소리 설명 입력 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `...-0.6B-Base` | 참조 음성으로 목소리 복제 | 참조 음성 업로드 + 대사 |

```bash
python3 server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

그 밖의 옵션: `--device cpu|cuda:0|mps`, `--dtype bfloat16|float32`, `--flash-attn on|off`, `--port 9000`, `--host 0.0.0.0`(같은 네트워크의 다른 기기에서 접속).

### 완전히 오프라인으로 쓰기

모델을 미리 폴더로 받아 두고 그 경로를 지정하면 됩니다.

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir ./models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

```bash
python3 server.py --model ./models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

MP3 인코더는 `vendor/`에 들어 있습니다. DOCX·PDF 읽기 라이브러리는 기본적으로 CDN에서 불러오므로,
오프라인에서 쓰려면 `mammoth.browser.min.js`, `pdf.min.js`, `pdf.worker.min.js`를 `vendor/`에 넣어 두세요.

## 동작 방식

1. 글을 문장 단위로 잘라 "구간당 최대 글자 수"(기본 200자) 이하로 묶습니다.
2. 각 구간을 로컬 서버의 Qwen3-TTS로 차례로 합성합니다. 진행률과 남은 시간을 표시합니다.
3. 브라우저에서 오디오를 이어 붙이고(구간 사이 쉼, 음량 정규화) MP3로 인코딩합니다.

실패한 구간은 **실패 구간 재시도** 또는 **성공 구간만 합치기**를 할 수 있습니다.
목소리 복제는 본인 목소리이거나 사용 허락을 받은 목소리에만 사용하세요.
