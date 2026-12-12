# Демо распознавания речи

Здесь лежат два коротких аудио и их автоматические расшифровки — для проверки
ASR без запуска бота (требование ТЗ).

| Файл | Расшифровка | Ожидаемый класс |
|---|---|---|
| `asr_fake.mp3` | «учёные изобрели таблетку от сарказма а инопланетяне потребовали гражданства» | фейк |
| `asr_real.mp3` | «центральный банк сохранил ключевую ставку на прежнем уровне» | правда |

Расшифровки также сохранены в `asr_fake.txt` и `asr_real.txt`.

Аудио синтезировано через `edge-tts` (голоса `ru-RU-DmitryNeural` и
`ru-RU-SvetlanaNeural`), чтобы демо воспроизводилось без записи микрофоном.
Для показа бота лучше записать настоящее голосовое сообщение в Telegram.

Проверить распознавание:

```bash
python scripts/transcribe.py demo/asr_fake.mp3
python scripts/transcribe.py demo/asr_real.mp3
```

Модель: Vosk Small Russian (ONNX, `alphacep/vosk-model-small-ru`), скачивается
командой `python scripts/download_vosk.py` в `models/vosk/`.
