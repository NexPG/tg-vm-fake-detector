# Демо распознавания речи

Здесь лежат короткие аудио и их автоматические расшифровки — для проверки
ASR без запуска бота (требование ТЗ).

| Файл | Расшифровка | Ожидаемый класс |
|---|---|---|
| `asr_fake.mp3` | «учёные выяснили что кофе заменяет сон» | фейк (ru) |
| `asr_real.mp3` | «центральный банк сохранил ключевую ставку на прежнем уровне» | правда (ru) |
| `asr_en.mp3` | «scientists prove that coffee cures everything» | фейк (en) |

Расшифровки также сохранены в `asr_fake.txt`, `asr_real.txt` и `asr_en.txt`.

## Картинка

`image_example.png` — простая карточка с английским текстом. Отправьте её
боту как фото: OpenCode vision опишет картинку, описание придёт отдельным
сообщением, а затем бот пришлёт класс. В промпте запрещены 18+, мат и
оскорбления.

```bash
python scripts/demo_pipeline.py --image demo/image_example.png
```

Для этого нужен `OPENCODE_API_KEY` в `.env`.

Аудио синтезировано через `edge-tts`, чтобы демо воспроизводилось без записи
микрофоном.
Для показа бота лучше записать настоящее голосовое сообщение в Telegram.

Проверить распознавание (с автоматическим выбором языка):

```bash
python scripts/transcribe.py demo/asr_fake.mp3 --bilingual
python scripts/transcribe.py demo/asr_real.mp3 --bilingual
python scripts/transcribe.py demo/asr_en.mp3 --bilingual
```

Модели: Vosk Small Russian и английская Zipformer (ONNX, `sherpa-onnx`),
скачиваются командой `python scripts/download_vosk.py` в `models/vosk/`.
