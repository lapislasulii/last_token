# last_token · навигация команды

Состояние на 14 ноября 2026. Задача — ранжировать исходные боксы по вероятности ошибки. Выше score — раньше проверяет оператор.
При изменении лидера или рабочей ветки обновляйте этот файл и его копию CLAUDE.md одним коммитом.

## Какой результат считать опорным

- Лучший подтверждённый Public AP — **0,92465**. Его получили два файла: три YOLO11l × обычный/отражённый кадр, сопоставление один к одному и вето экспертов; второй дополнительно учитывает позу людей вне окна и видимые ноги.
- [Опорный CSV с позой](submissions/redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_pvote_nowin_legs_veto.csv) и [CSV без позы](submissions/redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_veto_veto.csv). Для сравнения новых вариантов используем первый: локальный AP **0,92579 / 0,92565** за 25/26 октября.
- Усиленная поза Маши — Public 0,92144; RF-DETR по людям — 0,91116; RF-DETR 1120 с половиной веса всех классов — 0,90664.
- Кандидат RF704 + RF1120 с порогом 0,30 и обычной позой дал локально 0,93924 / 0,94504. Public на дату записи неизвестен. [Последние проверки](reports/views_and_rf_threshold/README.md).

## Сборка опорного CSV с позой из сохранённых прогнозов

Пример для PowerShell из корня main. Нужны Git, Python с numpy, pandas, scipy, scikit-learn и распакованный датасет в data/rascar-hack-case-1. GPU для сборки не требуется. Команды создают отдельную рабочую копию рядом с репозиторием; исходные файлы эксперимента остаются на месте.

~~~powershell
git fetch origin
git worktree add --detach ../last_token-reproduce 2947fff
git -C ../last_token-reproduce restore --source=origin/main -- outputs/redetect_strong outputs/expert_veto
New-Item -ItemType Directory -Force ../last_token-reproduce/data, ../last_token-reproduce/submissions | Out-Null
New-Item -ItemType Junction -Path ../last_token-reproduce/data/rascar-hack-case-1 -Target (Resolve-Path data/rascar-hack-case-1).Path | Out-Null
python ../last_token-reproduce/tools/person_vote.py submit --tag strong --members base s1 s2 base_flip s1_flip s2_flip --skip-window --legs
~~~

Результат в submissions/ отдельной копии, имя совпадает с опорным CSV с позой выше. Для повторной сборки используйте свободную папку. Команда submit в этом скрипте только создаёт локальный CSV.

## Где код и отчёты

| Где искать | Для чего |
|---|---|
| main | Готовые CSV, исходные прогнозы, кэши и [инструкция по просмотрщику](reports/predictions_release.md). tools/view_frame.py показывает кадры, tools/submission_auditor.py проверяет файл, tools/expert_veto.py готовит признаки вето. |
| [codex/redetect-strong](https://github.com/lapislasulii/last_token/tree/codex/redetect-strong/tools) | Рабочие версии redetect.py (детекторы, отражения, matching), person_vote.py (лидер), rfdetr_judge.py (оценка сохранённых прогнозов RF-DETR). Скрипт оценки опубликован; локальные скрипты обучения RF-DETR — отдельный этап. |
| [feat/sam-geometry](https://github.com/lapislasulii/last_token/tree/feat/sam-geometry) | Эксперименты Маши с позой; начать с reports/team_summary_pose_family.md. |
| feat/submission-auditor-v2 и validation | Разработка аудитора и проверок метрики. |
| feat/redetect-ensemble, feat/self-training, codex/synthetic-boxes | История ансамбля, псевдоразметки и синтетических боксов. |
| [Разбор ошибок](reports/error_review/README.md), [RF-DETR по людям](https://github.com/lapislasulii/last_token/blob/2947fff/reports/rfdetr_judge.md) | Проверки конвенций разметки, классов, границ рамок и вклада RF. |
| docs/current_solution.md, reports/kaggle_results.md, tools/train_logreg.py, train_temporal.py, train_clip_spatial.py, train_visual*.py | Исторические решения и результаты ранних этапов. Остальные тематические отчёты описывают конкретный эксперимент; актуальный лидер указан выше. |

## Как проверять и публиковать изменения

- До запуска записать формулу, опорный CSV и критерии. Отчётность — общий AP каждого отложенного дня и устойчивость при исключении кадров. Несколько боксов одного кадра зависимы.
- Метки train и ручные рамки использовать только в соответствующем обучении или для оценки. Test служит для автоматического инференса. Исключить ручные исправления test и подбор по скрытым ответам.
- Новые артефакты в outputs/, oof/ и submissions/ писать под новыми именами. Перед передачей проверить 362 уникальных ID шаблона, конечность score и диапазон [0,1].
- Отправка на Kaggle — только по явному решению команды. Пуш в GitHub и оценка Kaggle — отдельные действия.
