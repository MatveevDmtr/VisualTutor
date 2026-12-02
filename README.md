# Visual Tutor

Локальная учебная студия для математики, программирования и ML. FastAPI ведёт урок через LangGraph и обращается к локальной модели через llama.cpp. Браузер показывает диалог и интерактивную доску. SQLite хранит уроки, реплики, материалы и данные проверки знаний. Faster Whisper, Piper и многоязычная E5 работают с файлами моделей на диске.

## Подключение к серверу

Для запуска Visual Tutor на сервере с видеокартой подключитесь к нему обычным SSH. Подставьте свои логин и адрес вместо значений в примере.

```bash
ssh user@gpu-server.example
```

Ответы озвучиваются по умолчанию. Tutor выбирает русский или английский голос по языку реплики. В «Настройках звука» можно выбрать голос вручную или отключить озвучивание. Если браузер запрашивает разрешение на воспроизведение, нажмите «Воспроизвести звук».

Изменения доски сохраняются сразу. После письменного ответа модель готовит короткое устное объяснение с ключевыми идеями и аналогиями. Во время речи указка выделяет объект доски, о котором идёт речь.

Кнопка «Микрофон» или `Alt+M` в активной вкладке начинает запись и прерывает текущий ответ. Повторное нажатие завершает запись и отправляет её преподавателю. Если включено завершение по паузе, запись отправляется автоматически. Кнопка «Остановить ответ» прерывает генерацию и сбрасывает очередь воспроизведения.

## Запуск из исходников

Потребуются Python 3.12, uv и Node.js 22. Выполняйте команды в корне проекта. Команда установки моделей обращается к публичному хранилищу только на этапе подготовки и проверяет SHA-256 каждого файла.

```bash
uv sync --locked --extra voice --no-install-project
npm --prefix frontend ci
npm --prefix frontend run build
uv run --no-sync python scripts/setup_models.py
cp .env.example .env
```

В `.env` задайте `TUTOR_LLAMA_URL` для локального API llama.cpp и `TUTOR_MODEL` для идентификатора, который возвращает `/v1/models`. Для голоса и поиска по материалам раскомментируйте пути к установленным моделям.

```bash
uv run --no-sync python -m uvicorn visual_tutor.app:app --host 127.0.0.1 --port 8000 --ws-max-size 131072
```

При локальном запуске интерфейс доступен на [127.0.0.1:8000](http://127.0.0.1:8000). `/api/health` проверяет состояние приложения, а `/api/model` — доступность модели. Git исключает `.env`, базы данных и веса.

## Русская озвучка Silero

Silero v5.6 можно использовать для русского голоса. Отдельный процесс синтеза работает на CPU через loopback. Piper используется для английской речи и как резервный русский голос.

Создайте отдельное окружение Python 3.12, установите `torch==2.10.0+cpu` из официального индекса PyTorch и скачайте `v5_6_ru.pt` из каталога Silero. Запустите сервис этим интерпретатором из корня проекта.

```bash
python scripts/silero_service.py --model /path/to/v5_6_ru.pt --sha256 04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e --speaker xenia
```

Включите `TUTOR_SILERO_URL` в `.env`. Веса v5.6 опубликованы для некоммерческого использования. [Установка PyTorch](https://pytorch.org/get-started/previous-versions/) · [Каталог моделей Silero](https://github.com/snakers4/silero-models/blob/master/models.yml) · [Лицензия Silero](https://github.com/snakers4/silero-models/blob/master/LICENSE)

## Проверки

```bash
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check visual_tutor tests scripts
npm --prefix frontend run build
uv run --no-sync python -m scripts.live_check --voice
npx --prefix frontend playwright install chromium
npm --prefix frontend run test:e2e
```

Сквозной тест создаёт временный урок, проверяет реальный ответ локальной модели, изменение доски, ссылку на страницу PDF и голосовой цикл RU/EN. Для браузерной проверки укажите `TUTOR_BROWSER_URL`, если приложение работает на другом порту. Сценарий микрофона запускается с `TUTOR_BROWSER_MIC_WAV`, содержащей путь к тестовой записи PCM WAV, и использует имитированный вход Chromium.

Подробности в [архитектуре](docs/ARCHITECTURE.md), [журнале проверки](docs/PROGRESS.md) и [известных ограничениях](docs/KNOWN_ISSUES.md).

Для локального замера речи и записи WAV-примеров используйте следующий запуск.

```bash
uv run --no-sync python -m scripts.voice_benchmark --output data/voice-baseline
```
