# Grain Analysis App

Структура приложения:

- `backend/` - FastAPI backend, интеграция с ECPN, постобработка, метрики, модели PostgreSQL.
- `frontend/` - React/Vite frontend, в Docker отдаётся через nginx.
- `scripts/` - служебные скрипты для пакетной обработки через API.
- `storage/outputs/` - сохранённые исходные файлы, подготовленные изображения, маски, карты зёрен и другие артефакты анализа, доступные как `/outputs/...`.
- `docker-compose.yml` - запуск базы, backend и frontend.

Перед запуском установите Docker с поддержкой Compose. Из корня репозитория загрузите веса ECPN и запустите приложение.

```powershell
git lfs pull
cd app
docker compose up -d --build
```

Интерфейс доступен по адресу [http://localhost:3000](http://localhost:3000). Docker использует CPU-версию PyTorch и веса `.pth` из `backend/models/ecpn/`.

Для повторного запуска используйте ту же папку.

```powershell
docker compose up -d
```

`--build` нужен после изменений frontend, Dockerfile, зависимостей или кода, используемого worker. Сервис backend читает Python-файлы из локальной папки через `docker-compose.override.yml` и перезапускается при их изменении.

Каждый анализ хранится в отдельной папке `storage/outputs/<run_id>/`: исходные файлы находятся в `source/`, подготовленные изображения в `prepared/`, маски и карты зёрен сохраняются рядом с шагами обработки.
