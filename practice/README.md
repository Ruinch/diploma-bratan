# Исторические пакеты и совместимость

Для повседневной работы используйте [карту проекта](../README.md). Этот каталог сохраняет исходные пути результатов, данных и скриптов, на которые ссылаются закреплённые протоколы и модели.

## Куда перейти

| Содержимое прежнего practice | Новый вход |
| --- | --- |
| `research/` | [src/research](../src/research/README.md); код физически перенесён, старый путь — ссылка. |
| `demo/`, текущий runtime и формы разметки | [apps](../apps/README.md). |
| `sources/`, `lab/` | [src](../src/README.md). |
| `data/`, `derived/` | [data](../data/README.md). |
| `artifacts/` и закреплённый C1 | [models](../models/README.md). |
| `completion_20261023/` | [experiments/current](../experiments/current/START_HERE_RU.txt): обучение C1. |
| `research_vnext_20261023/` | [experiments/uncertainty](../experiments/uncertainty/START_HERE_RU.txt): последующий этап V1. |
| `parallel_*`, `next_*`, `execute_*`, `solo_*` | [experiments/history](../experiments/history/). |
| `audit_after_review_20261023/`, `cleanup_20261023/` | [audits](../audits/README.md); физически перенесены, старые пути — ссылки. |
| `DATASET_RESEARCH.md` | [theory/datasets](../theory/datasets/DATASET_RESEARCH.md). |

## Почему часть файлов остаётся здесь

В сохранённых протоколах есть точные пути и SHA-256 кода; сериализованные модели используют старые Python-импорты. Перемещение некоторых пакетов меняет результат `Path.resolve()` и нарушает проверку выпуска даже при наличии ссылки. Поэтому `completion_20261023`, `solo_20261023`, `next_20261023`, `research_vnext_20261023`, `shadow`, `lab`, `v2`, `exploratory`, старые данные и плоские скрипты сохраняют физическое расположение.

Имена Python-модулей `practice.research.*` и `research.*` также сохранены. Перенос общего кода в `src` не вводит новый импорт `src.research.*` для существующих моделей.

`current.py` относится к прежнему протоколу `next_20261023`. Актуальная общая сводка теперь запускается из корня:

```powershell
.venv/Scripts/python.exe -B project.py status
.venv/Scripts/python.exe -B project.py verify
```

Исходная инструкция до перестройки сохранена [в архиве](../audits/structure_20261023/original_docs/practice/README.md). Она описывает исторические команды и состояния, а не общий текущий статус.
