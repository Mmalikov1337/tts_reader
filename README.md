### Silero TTS (офлайн, локально) — CLI

Небольшое консольное приложение для синтеза речи **без облачных API** на базе **официальных Silero TTS** моделей из `snakers4/silero-models` (PyTorch).

### Требования

- Python 3.9+
- Установленный PyTorch

### Установка

```bash
pip install -r requirements.txt
```

На Windows установка PyTorch может требовать команды с сайта PyTorch (CPU/CUDA сборки).

Примечание: для **последних** RU-моделей Silero (линейка `v5_*`) требуются дополнительные зависимости `numpy` и `scipy` — они уже включены в `requirements.txt`.

### CUDA / GPU на Windows (рекомендуется)

Чтобы точно работал `device=cuda`, используйте Python **3.12** и отдельное venv:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -c "import torch; print(torch.version.cuda); print(torch.cuda.is_available())"
```

Запуск CLI / WEB через venv:

```powershell
.\.venv\Scripts\python tts.py --device cuda --text "Привет мир" --voice aidar --out output.wav
.\.venv\Scripts\python web.py --device cuda
```

### Запуск

- **Из строки**:

```bash
python tts.py --text "Привет мир" --model v5_ru --voice eugene --out output.wav
```

- **Из файла**:

```bash
python tts.py --text-file input.txt --voice kseniya --speed 1.1 --sample-rate 48000 --out out.wav
```

- **Список доступных голосов**:

```bash
python tts.py --list-voices
```

- **Список доступных моделей**:

```bash
python tts.py --list-models
```

- **Скачать/подготовить модель заранее**:

```bash
python tts.py --model v5_1_ru --download-model
```

### Веб-интерфейс (локально)

Запуск:

```bash
python web.py
```

Откройте в браузере: `http://127.0.0.1:5000`

В веб-форме можно выбрать **голос**, **скорость**, **sample rate**, **device (cpu/cuda)** и **имя выходного WAV**.

Также можно выбрать **модель** (например `v5_ru`, `v5_1_ru`, `v4_ru`) и перейти в раздел **“Модели”** для скачивания весов заранее.

### Аудиокниги (epub / fb2 / pdf)

В веб-интерфейсе есть раздел **“Аудиокниги”**:

- Загружаете книгу (`.epub`, `.fb2`, `.pdf`)
- Сервис извлекает текст и режет на небольшие куски
- Можно выбрать позицию (номер куска) и слушать дальше “в реальном времени”
- Есть **выбор голоса**, **скорости**, **sample rate**, **device** (громкость — через стандартный контрол аудио браузера)

Файлы книги и кэш аудио хранятся локально в папке `./books/`.

### Фоновая музыка (music/)

Если положить аудио-файлы в папку `./music/` (например `.mp3/.wav/.ogg`), внизу интерфейса появится **глобальный плеер**:

- доступен на всех страницах
- играет параллельно с озвучкой книги (отдельный плеер)
- умеет play/pause/next/prev и запоминает последний трек/позицию

### Быстрый запуск через .bat (Windows)

- `run_web.bat` — поднимет/обновит `.venv` на Python 3.12, поставит CUDA PyTorch и запустит веб:

```bat
run_web.bat
```

- Принудительно CPU:

```bat
run_web.bat cpu
```

- `run_tts.bat` — запуск CLI через `.venv`:

```bat
run_tts.bat --text "Привет мир" --voice aidar --device cuda --out output.wav
```

### Параметры

- `--voice`: голос (speaker), например `aidar`, `kseniya` (посмотрите через `--list-voices`)
- `--speed`: скорость речи (если поддерживается версией Silero модели)
- `--sample-rate`: частота дискретизации WAV (обычно `24000` или `48000`)
- `--log-dir`: папка для логов запуска (stdout/stderr), по умолчанию `./logs`
- `--text` / `--text-file`: источник текста
- `--out`: путь к выходному WAV

### Офлайн-режим

Синтез идёт **полностью локально** (без облачных запросов).

Важно: **вес модели скачивается один раз** и сохраняется в кеш (`TORCH_HOME` / стандартный кеш PyTorch). После этого можно работать **полностью офлайн**.

Если `torch.hub` не может скачать репозиторий (например, из-за ошибок сети), используйте локальный клон `snakers4/silero-models`:

```bash
git clone https://github.com/snakers4/silero-models
python tts.py --repo-dir ./silero-models --list-voices
```


