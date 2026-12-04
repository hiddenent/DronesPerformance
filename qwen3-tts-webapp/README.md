# Qwen3-TTS → MP3 변환기

텍스트를 붙여넣거나 문서(TXT·MD·SRT·CSV·DOCX·PDF)를 올리면 Qwen3-TTS로 음성을 합성해 하나의 MP3 파일로 내려받을 수 있는 웹앱입니다.

## 파일

| 파일 | 설명 |
|---|---|
| `index.html` | 웹앱 전체 (HTML·CSS·JS 한 파일) |
| `server.py` | 선택 사항. index.html을 제공하고 DashScope 호출을 대신해 CORS 문제를 피하는 로컬 서버 (표준 라이브러리만 사용) |

## 실행

```bash
python3 server.py
```

브라우저에서 `http://127.0.0.1:8000`을 열고 DashScope API 키를 넣은 뒤 **MP3 생성하기**를 누릅니다.
키를 서버에 두려면 `DASHSCOPE_API_KEY=sk-... python3 server.py`로 실행하세요.

`index.html`을 그냥 열어도 동작하지만, DashScope가 브라우저 직접 호출(CORS)을 막으면 `server.py`로 실행해야 합니다.

## TTS 서버

- **Alibaba Cloud Model Studio (DashScope)**: `qwen3-tts-flash`, `qwen3-tts-instruct-flash`(말투 지시문 지원). 국제/중국 리전 선택.
- **직접 띄운 Qwen3-TTS**: vLLM-Omni처럼 OpenAI 호환 `/v1/audio/speech`를 제공하는 서버. 예) `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, 한국어 목소리 `Sohee`. 이 서버는 CORS를 허용해야 합니다.

## 동작 방식

1. 글을 문장 단위로 잘라 "구간당 최대 글자 수"(기본 300자) 이하로 묶습니다.
2. 각 구간을 Qwen3-TTS로 합성합니다 (동시 요청 수 조절, 실패 시 자동 재시도).
3. 브라우저에서 오디오를 이어 붙이고(구간 사이 쉼, 음량 정규화) [lamejs](https://github.com/zhuker/lamejs)로 MP3로 인코딩합니다.

실패한 구간은 목록에서 사유를 확인하고 **실패 구간 재시도** 또는 **성공 구간만 합치기**를 할 수 있습니다.
lamejs·mammoth(DOCX)·pdf.js(PDF)는 필요할 때 jsDelivr CDN에서 불러옵니다.
