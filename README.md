# Sound Scout

Sound Scout разбирает запись русской речи. Результат — три раздельных слоя: транскрипт ASR,
акустические измерения, наблюдения аудиомодели. Входы — CLI, MCP stdio и плагин Hermes.

## Что работает сейчас

Состояние на 2026-11-28.

- Инструмент не готов: русская квалификация (Gate 1) не пройдена
  ([#29](https://github.com/renidere/sound-scout-plugin/issues/29)).
- Audio backend не подключён (`backend = none`). Итог анализа со слоем `sound` — `partial`.
- Подключение backend с READY — открытая [#90](https://github.com/renidere/sound-scout-plugin/issues/90).
  Затем нужна квалификация [#30](https://github.com/renidere/sound-scout-plugin/issues/30).
  Пакет из 52 клипов уже подготовлен в [#29](https://github.com/renidere/sound-scout-plugin/issues/29);
  человеческая разметка отложена владельцем до подходящего backend. Её и квалификации пока нет.
- `word_prominence` встроен в `measurements` ([#206](https://github.com/renidere/sound-scout-plugin/issues/206)).
  Индекс различает слова с pitch accent на RuPro: AUC 0,763, 95 % CI 0,739–0,788,
  coverage 0,831 ([отчёт #199](docs/eval/2026-11-28-prosody-rupro-1.md)). Это узкое
  измерение, без проверенного порога; дикция, смысловой акцент и вся просодия им не проверены.
- Диагностика [#205](https://github.com/renidere/sound-scout-plugin/issues/205) дала
  `audio advantage shown`, но неречевые контроли не пройдены
  ([отчёт](docs/eval/2026-11-28-forced-choice-205.md)). Это ограничение надёжности
  ответов на контролях; оно не доказывает отсутствие восприятия признаков речевого сигнала.
  Предложенный контроль — подстановка другой русской реплики, не иноязычное аудио; это
  необязательный новый опыт, который сам по себе не даст READY или квалификацию.

Закрытые задачи и зелёный CI подтверждают выполненные инженерные проверки. Установленная версия
и работающий процесс проверяются отдельно: коммит в `main` сам по себе не обновляет Hermes.

| Часть | Код |
|---|---|
| Транскрипт и измерения | `src/sound_scout/asr.py`, `src/sound_scout/acoustics.py`, `src/sound_scout/prominence.py`, `src/sound_scout/rates.py` |
| Отчёт и сравнение попыток | `src/sound_scout/report.py`, `src/sound_scout/comparison.py` |
| Очередь заданий | `src/sound_scout/jobs.py` |
| MCP stdio, 9 инструментов | `src/sound_scout/mcp_server.py`, `docs/mcp.md` |
| Плагин Hermes: рекордер, карточка задания, заметка в чат | `hermes/plugin/sound-scout/` |
| Skill Hermes | `hermes/skills/speech-review/SKILL.md` |

На станции разработки сервер подключён к Hermes 2026-11-19
([#40](https://github.com/renidere/sound-scout-plugin/issues/40)). Плагин работает в gateway и в
Windows Desktop. Приёмка — `docs/acceptance/A01-A14.md`.

## Интеграция с другими харнесами

| Клиент | Вход | Проверено |
|---|---|---|
| MCP-клиент со stdio (Claude Code, Codex CLI, Cursor) | `sound-scout serve` | только Hermes |
| Агент с shell, скрипт, CI | `sound-scout … --json` | да |
| Hermes Desktop | плагин: рекордер, привязка к чату, заметка | да |

- Синхронный анализ — `speech_analyze`. Асинхронный — `speech_job_submit`, затем опрос
  `speech_job_status` и `speech_job_result`.
- Задания выполняет runner (`sound-scout jobs start`). Без runner задание остаётся `queued`.
- Файл лежит на хосте сервера внутри `allowed_roots`. Сервер пишет только в `data_root`.
- Заметка в чат есть только в Hermes. Другой клиент сам опрашивает статус.

Подробно — `docs/mcp.md`, `docs/hermes-install.md`.

## Зависимости

Python 3.13 и `uv`, системный FFmpeg, `faster-whisper` (ASR по умолчанию), `onnxruntime`
(Silero VAD), `praat-parselmouth` (F0), `mcp`. Опциональный русский ASR GigaAM v4 RNN-T работает
в отдельном установленном runtime. Версии, лицензии и SHA-256 — `docs/dependencies.md`.

## Модели на стенде

Стенд — станция разработки, без сети. По умолчанию распознавание работает на CPU.

| Роль | Модель |
|---|---|
| ASR по умолчанию | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` @ `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, int8 |
| ASR по `asr.engine = "gigaam"` | GigaAM `v4_rnnt`, CPU или постоянный CUDA-процесс приложения, пины в `docs/dependencies.md` §9 |
| VAD | Silero VAD из `faster-whisper` |
| Audio backend | нет (`backend = none`) |

Кандидаты audio backend не прошли Gate 0. Вердикт у всех — NOT READY.

| Кандидат | Решение |
|---|---|
| Gemma 4 E4B-it, GGUF | `docs/decisions/0007-gate0-result.md` |
| Borealis-5b-it | `docs/decisions/0010-gate0-borealis.md` |
| GigaChat3.1-Audio-10B-A1.8B (не выполнено предусловие P3, о слухе модели вердикт не говорит) | `docs/decisions/0011-gate0-gigachat-audio.md` |
| Qwen3-Omni-30B-A3B-Instruct, GGUF и bf16 на GPU | `docs/decisions/0023-gate0-qwen3-omni.md`, `docs/decisions/0028-gpu-reference-gate0.md` |
| Qwen2.5-Omni-7B, GGUF и bf16 на GPU | `docs/decisions/0024-gate0-qwen25-omni.md`, `docs/decisions/0028-gpu-reference-gate0.md` |
| Gemma 4 12B-it, GGUF (сторож памяти остановил прогон на запросе 32 из 42; вердикт от остановки не зависит) | `docs/decisions/0031-gate0-gemma4-12b.md` |
| Qolda-AVL-5B, GGUF на своей сборке llama.cpp | `docs/decisions/0032-gate0-qolda-avl-5b.md` |
| Silero VAD-гейт и закрытые вопросы перед Qolda-AVL-5B | `docs/decisions/0035-gate0-vad-qolda.md` |
| MOSS-Audio-8B-Thinking-ru, диагностический прогон | [#90](https://github.com/renidere/sound-scout-plugin/issues/90#issuecomment-7024154195) |

## Чем можно заменить

Кандидаты не проверены. Замена требует решения владельца и записи в `docs/dependencies.md`.
Кандидат audio backend проходит Gate 0.

| Роль | Кандидат | Лицензия | Источник |
|---|---|---|---|
| ASR | GigaAM-v3 | MIT | https://huggingface.co/ai-sage/GigaAM-v3 |
| ASR | T-one | Apache-2.0 | https://huggingface.co/t-tech/T-one |
| ASR | Parakeet-TDT-0.6B-v3 | CC-BY-4.0 | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 |
| ASR | Canary-1B-v2 | CC-BY-4.0 | https://huggingface.co/nvidia/canary-1b-v2 |

## Документы

- `docs/spec/REQUIREMENTS.md` — назначение, архитектура, R01–R12, контракт результата, Gate 0–3,
  приёмка T01–T10.
- `docs/spec/AGENT_PROMPT.md` — поручение агенту-разработчику и границы полномочий.
- `docs/spec/AUDIO_REVIEW_PROMPT.md` — черновик инструкции audio backend и правила использования
  результата в Hermes.
- `docs/eval/PROTOCOL.md` — протокол квалификации слоя звучания (Gate 1): категории событий,
  корпус и манифест, dev/held-out, сопоставление интервалов, пороги, abstention, контроли.
- `docs/workflow.md` — как устроена автономная работа через задачи.
- `CLAUDE.md` — правила работы в репозитории для агентов.

## Приватность

Записи пользователя, расшифровки, личные отчёты, ключи и локальные пути в репозиторий не входят.
Development-данные и существующий акустический слой описаны в `local/HANDOFF.md` вне git. Тесты
синтезируют аудио сами.

## Установка и запуск

Нужны Python 3.13, [`uv`](https://docs.astral.sh/uv/) и системный FFmpeg (`ffmpeg` в `PATH`:
`apt install ffmpeg`, `brew install ffmpeg`). Установка из корня репозитория:

```sh
uv sync            # создаёт .venv и ставит пакет с dev-инструментами по uv.lock
uv run sound-scout --version
uv run sound-scout --help
```

`uv run sound-scout doctor` печатает таблицу состояния компонентов (`decoder`, `asr`,
`acoustics`, `audio_review`: `ready | unavailable | unvalidated | permission_required` с причиной,
отпечатком и временем последнего smoke-теста), `--json` — тот же отчёт в JSON; код возврата 0 при
любых статусах, это диагностика, а не проверка. `ready` требует smoke-receipt
(`<data_root>/receipts/<компонент>.json`), совпадающий с текущим отпечатком компонента; `doctor`
только читает его, ничего не пишет, не скачивает и не запускает inference.

Receipt для `decoder`, `acoustics` и `asr` оператор получает командой `smoke`, затем проверяет
`doctor`:

```sh
uv run sound-scout smoke            # decoder и acoustics; или `smoke decoder`, `smoke acoustics`
SOUND_SCOUT_DEV_AUDIO=<development-запись> uv run sound-scout smoke asr
uv run sound-scout doctor
```

`smoke` читает ту же конфигурацию, что и `doctor`, ставит сетевой guard и по-настоящему
прогоняет компоненты на синтетическом сигнале: настоящий FFmpeg декодирует WAV PCM 48 кГц длиной
1 с (точное число отсчётов, совпадение с записанным сигналом), настоящие Silero VAD и Praat
измеряют формантный контроль с F0 150 Гц (p50 в пределах ±3 %, одна речевая область) и цифровую
тишину (ни одной речевой области). Записи пользователя и сеть не нужны; сама команда пишет только
временный `<data_root>/.smoke-*`, который удаляется, и `receipts/`. Телеметрия onnxruntime
(через него работает детектор речи) выключается до его импорта (`ORT_DISABLE_TELEMETRY=1`) при
любом `network.allow`, поэтому вне data root ничего не пишется. Receipt пишется только при успехе всех проверок; при неудаче команда печатает `<компонент>: failed: <причина>`, завершается с кодом 1, а
прежний receipt остаётся нетронутым. Повторяйте `smoke`, когда `doctor` пишет, что receipt
устарел (`stale`): после обновления FFmpeg или пакетов (`praat-parselmouth`, `onnxruntime`,
`faster-whisper`, `sound-scout`) и после смены `budgets`.

`smoke asr` запускается только по имени: синтетический сигнал не доказывает, что ASR слышит речь,
поэтому команда читает development-запись с речью из `SOUND_SCOUT_DEV_AUDIO` (путь внутри
`allowed_roots`, как у `analyze`) и распознаёт её настоящей моделью из конфигурации — только уже
установленной faster-whisper из локального кэша Hugging Face или GigaAM из настроенного runtime,
offline и без загрузки. Запись проходит тот же путь, что в `analyze` (FFmpeg, выбор канала, 16 кГц,
лимиты размера, длительности и числа каналов, бюджеты FFmpeg), но в самом процессе команды, без
worker'а анализа. Для GigaAM его собственный subprocess ограничен `worker_deadline_seconds` и
`max_subprocess_memory_mib`. Сырой транскрипт пишется во временный `<data_root>/.smoke-*` и
удаляется вместе с ним. Receipt `receipts/asr.json` пишут `asr.write_smoke_receipt` или
`gigaam.write_smoke_receipt` через `doctor.write_receipt` только для завершённого распознавания настоящей `WhisperModel` или
`GigaAMDualASR` хотя бы с одним словом и без пометки `suspect_hallucination`; в нём идентичность
кода, модели и среды, счётчики и время, у faster-whisper также вероятности, а `input` имеет вид
`"development recording, 10.6 s"` — ни текста транскрипта, ни путей. Отказ — переменная не
задана, модели нет, запись вне `allowed_roots`, в записи нет речи, receipt отклонён — печатает
`asr: failed: <причина>`, даёт код 1 и не трогает прежний receipt. `doctor` в обоих случаях только
читает receipt. Подкоманда `serve` запускает MCP stdio сервер с инструментами
`speech_capabilities`, `speech_analyze`, `speech_compare`, `speech_job_submit`,
`speech_job_status`, `speech_job_result`, `speech_job_cancel`, `speech_job_retry`,
`speech_job_redeliver` (описание и схемы — `docs/mcp.md`).
Локальная конфигурация —
`sound-scout.toml` (копия `sound-scout.example.toml`, в git не входит): `doctor`, `smoke`, `analyze` и
`compare` читают её через `sound_scout.config.load()` из текущего каталога или по пути в `SOUND_SCOUT_CONFIG`;
`serve` читает её так же. Обязательны
`allowed_roots` и `data_root`, остальное — безопасные умолчания из примера. Без файла — явная
ошибка (код 1), не умолчания для путей. Корень с запрещённым именем в пути (`.env*`, `.ssh`,
`.hermes`, `sound-scout.toml`, плейлисты) отклоняется при загрузке, кроме медиакаталога Hermes:
`~/.hermes/cache/audio`, legacy `~/.hermes/audio_cache` и те же каталоги профиля
`~/.hermes/profiles/<имя>/…` — с ровно одним `.hermes` в пути; часть пути от `.hermes` и ниже
должна совпадать с реальным путём: symlink выше `.hermes` допустим, а symlink, скрывающий
`.hermes` под другим именем (например `media` -> `.hermes`), отклоняется. `~/.hermes/attachments` и другие каталоги Hermes корнем не разрешены; ниже корня
запрещённые имена отклоняются по-прежнему. Ограничения входа через медиакаталог Hermes:
голосовое сообщение при `stt.enabled: true` доходит до модели только расшифровкой, без пути, —
запись присылайте аудиофайлом или документом; Hermes удаляет медиакэш через 24 часа; Telegram Bot
API скачивает вложения до 20 МБ; нужен `terminal.backend: local`; `cache/audio` — общий пул всех
собеседников, схема рассчитана на однопользовательский gateway. Ни один флаг CLI не задаёт allowed roots, data root,
модель, backend или бюджеты: это настройки оператора (R12), такой флаг отклоняется как неизвестный.

```sh
uv run sound-scout analyze <файл> [--request-id ID] [--layers content,measurements,sound] [--task ТЕКСТ] [--intent ТЕКСТ] [--json]
uv run sound-scout compare <run_id A> <run_id B> --criterion emphasis_on:<слово> [--json]
uv run sound-scout jobs submit <файл> [--request-id ID] [--mode quick|targeted|full|auto] [--previous-run-id RUN_ID --criterion emphasis_on:<слово>] [--layers …] [--task ТЕКСТ] [--intent ТЕКСТ] [--connection …] [--profile …] [--session-id …] [--submitter cli] [--json]
uv run sound-scout jobs status|result|report|cancel|retry <job_id> [--json]
uv run sound-scout jobs run [--exit-when-idle]
uv run sound-scout jobs start|recover|limits [--json]
uv run sound-scout jobs redeliver <job_id> [--json]
uv run sound-scout jobs seen --session-id SESSION_ID --attempt ATTEMPT <job_id> [--json]
uv run sound-scout jobs bind --session-id SESSION_ID [--profile PROFILE] [--connection CONNECTION] <job_id> [--json]
uv run sound-scout jobs deliver-next --profile PROFILE --loop LOOP [--idle-chat IDLE_CHAT] [--busy-chat BUSY_CHAT] [--json]
uv run sound-scout jobs deliver-end --outcome OUTCOME [--error ERROR] <job_id> [--json]
```

`jobs` — файловая очередь заданий (`sound_scout.jobs`, решение 0013 § 3.6): `submit` за доли секунды пишет `<data_root>/jobs/<job_id>/job.json` и печатает `job_id`; проверка входа (ffprobe) — первая стадия runner, не `submit`. Повтор `--request-id` с тем же запросом возвращает то же задание, с другим — `request_mismatch`. Сверх `jobs.max_queued_jobs` или `jobs.max_staging_bytes` — отказ `queue_full` или `staging_full`. `cancel` переводит задание из `queued` в `cancelled` сразу, у `running` оставляет маркер отмены. Состояние задания (`queued/running/finished/cancelled/failed`) отдельно от `status` результата: `result` печатает compact-ответ run последней попытки, у которой есть результат, с полями `job_state` и `attempt` (номер этой попытки); новая попытка без результата не скрывает результат прежней. Задания исполняет один runner: `jobs run` — в текущем процессе (для тестов и хостов без systemd; `--exit-when-idle` — выйти, когда очередь пуста), `jobs start` — через `systemd-run --user` как transient unit `sound-scout-jobs-runner` вне cgroup вызывающего (у unit gateway `KillMode=mixed`, его дочерние процессы гибнут при перезапуске). Runner единственный по `<data_root>/jobs/runner.lock` (второй — `runner_running`), берёт задания по порядку постановки в очередь (`queued_at`: `submit` или `retry`) и вызывает `app.analyze` с `request_id` попытки `<job_id>-a<n>`; `analyze.lock` берёт сам `app.analyze`, и при `busy` (идёт синхронный анализ) задание возвращается в очередь на своё место. Маркер отмены у `running` runner переводит в `CancelToken`, задание заканчивается `cancelled`. Отказ анализа — `failed` с кодом причины. Попытка хранит lease (boot_id, pid, время старта процесса, номер); после остановленного runner (перезагрузка, `kill`, `systemctl --user stop`) задание остаётся `running`, пока `jobs recover` не отметит попытку `interrupted` и не вернёт задание в очередь — следующая попытка видна как `<job_id>-a<n+1>`; сами повторы не происходят. `submit --mode` — режим плана: `quick` (слои `content` и `measurements`), `targeted` (названные `--layers`), `full` (все три слоя, audio backend только из конфигурации), `auto` (по умолчанию: `targeted` с `--layers`, иначе `full`); план с `capability_version` пишется в `job.json`, runner перед запуском сверяет его с текущей конфигурацией и отказывает (`plan_refused`) плану, который расширил бы корни, сеть или backend; бюджеты плана шире конфигурации не отклоняются, а сужаются до значений конфигурации. `retry` по явной команде ставит задание из `failed` или `cancelled` обратно в конец очереди с теми же `job_id` и `request_id`, следующая попытка — `<job_id>-a<n+1>`; другое состояние — `not_retryable` (решение `docs/decisions/0018-job-modes-and-retry.md`).

Остальные подкоманды `jobs`:

- `report` печатает `report.md` той попытки, которую возвращает `result`, до 256 KiB
  ([#108](https://github.com/renidere/sound-scout-plugin/issues/108)).
- `limits` печатает бюджеты, лимиты очереди и `jobs.staging_root` для плагина Hermes
  (`docs/decisions/0013-voice-note-integration.md` § 3.3, § 3.5).
- `redeliver` запрашивает повторную доставку заметки задания `delivery_unconfirmed`. Цикл
  плагина отправит её, только если метки задания нет в истории чата и историю удалось прочитать
  (`docs/decisions/0013-voice-note-integration.md` § 3.7,
  `docs/decisions/0018-job-modes-and-retry.md` «Повтор и доставка»).
- `seen` отмечает, что ход привязанного чата прочитал итог последней попытки; заметка этой
  попытке не идёт (`docs/decisions/0030-seen-attempt-no-note.md`).
- `bind` один раз привязывает задание `submitter = "mcp"` к чату итоговой заметки
  (`docs/decisions/0025-mcp-chat-binding.md`).
- `deliver-next` и `deliver-end` — внутренние команды цикла доставки плагина Hermes; оператор их
  не вызывает (`docs/decisions/0013-voice-note-integration.md` § 3.7).

`--task` — формулировка упражнения, `--intent` — замысел говорящего (что он хотел выразить),
если пользователь его назвал; текст из записи или транскрипта в них не подставляется. Оба поля —
то же, что аргументы `task` и `intent` у `speech_analyze`: они входят в identity запроса
(`request_mismatch` при повторе `--request-id` с другими значениями), а по `intent` `compare`
выставляет причину `intent_differs`.

`analyze` вызывает `app.analyze` и печатает итог по compact-ответу (`--json` — сам compact-ответ
с полями `run_dir` и `reused`); run-каталог печатается относительно data root (`runs/<run_id>`). Код возврата
— по `status` результата: 0 `complete`, 3 `partial`, 4 `blocked`, 1 `failed`. `compare` вызывает
`app.compare` (критерии — `docs/decisions/0006-compare-rules.md`) и печатает вердикт, все причины
и файл `compare/<id>.json` (`--json` — сравнение целиком с полем `path`), код 0 при любом вердикте.
Отказ — ошибка конфигурации, путь вне allowed roots, вход не аудио, занятый lock, чужой
`request_id`, неизвестный run — одна строка в stderr `sound-scout <команда>: <код причины>:
<сообщение>`, код 1, без трассировки; `--verbose` добавляет в stderr путь конфигурации, полный путь
run-каталога и трассировку. Stdout содержит только ответ.

Анализ выполняет `sound_scout.app.analyze` — общая точка входа CLI и MCP. На один data root
одновременно идёт один анализ: lock `<data_root>/analyze.lock`, второй запрос сразу получает
`Busy` без ожидания (очередь заданий — `jobs`, выше). Этапы выполняет дочерний процесс-worker; его срок —
`budgets.worker_deadline_seconds`, по истечении worker и его дочерние процессы останавливаются, а
результат собирается из готовых этапов (`work/stage-<этап>.json`) как `partial`, а если не
завершился даже `prepare` — как `failed`. Отмена через
`CancelToken` освобождает worker не дольше чем за 2 с.

Для pre-commit-хуков установите [lefthook](https://github.com/evilmartians/lefthook) и выполните
`lefthook install`: перед коммитом по staged-файлам пройдут `ruff check` и `ruff format --check`.

## Run-каталог

Каждый запрос получает приватный каталог `<data_root>/runs/<run_id>/` (`request.json`,
`manifest.json`); оригинал остаётся read-only, все производные лежат только здесь:

- `source.json` и `work/decoded.f32` — SHA-256, метаданные и лимиты оригинала; декодированный
  поток как есть (float32, исходная частота и каналы), без ресемплинга и нормализации. Отчёт о
  каналах и базовые акустические измерения используют сигнал на исходной частоте.
- `work/mono16k.f32` и `work/mono16k.json` — производная для ASR и GigaAM VAD (`pause_spans`):
  рабочее моно после ресемплинга до 16 кГц системным ffmpeg (`prepare.mono16k`)
  и запись преобразования: исходная и целевая
  частота, ресемплер и его параметры, число отсчётов до и после, SHA-256 производной, версия
  ffmpeg. Длительность совпадает с оригиналом с точностью до 1 мс. Таймкоды транскрипта и пауз
  остаются на исходной шкале. Повторный вызов для того же run возвращает записанную производную.
- `asr/raw.json` и `asr/model-receipt.json` — сырой транскрипт и запись о модели;
  `transcript/corrected.json` — исправления отдельным слоем (см. ниже). У GigaAM `outputs.raw` и
  `outputs.e2e` хранят оба текста и слова с таймкодами; прежние `segments` и `text` представляют
  E2E для существующих потребителей. Поля вероятностей и logprobs Whisper не создаются.

При `asr.engine = "gigaam"` слой `content` добавляет `transcript.gigaam_candidates` в полный
`result.json`. В `report.md` смотри «Транскрипт → Кандидаты GigaAM для прослушивания». Возможный
повтор — два соседних слова в RAW и одно в E2E между теми же ориентирами. Возможная самокоррекция —
разные слова до и после «вернее» в обеих версиях. Правило берёт только доверенные сегменты, которые
пересекаются по времени и имеют ровно одну пару в другом выходе. Подозрительные соседи тоже учитываются
при выборе пары. Ориентиры уникальны в каждом сегменте. Нужны положительные пересечения таймкодов
сопоставленных слов. Правило игнорирует регистр, различие `ё`/`е` и знаки по краям слова. Оно не
склеивает слова через границы сегментов и не сопоставляет цифры с записью числа словами.

`completed` с пустым `items` означает, что правило не нашло совпадений; `unavailable` с `reason` —
что проверка недоступна, например нет одного из выходов или превышен лимит 8 192 сегментов и слов.
Если поиск прерывает deadline, общий результат — `partial`, а завершённый ASR и `asr/raw.json`
сохраняются.
Кандидаты ссылаются на слова в неизменном `asr/raw.json`. Это места для проверки по записи.
Точность и полноту на естественной речи не измеряли.
[Полное правило](https://github.com/renidere/sound-scout-plugin/issues/226#issuecomment-7656255502).

`analyze --layers content,measurements` (также с `sound`) добавляет `speech_rates` в
`result.json` → `measurements[]` и в раздел «Измерения» файла `report.md`. Сначала идёт запись,
затем фрагменты. Разрыв речи Silero от 800 мс разделяет фрагменты. Общий темп учитывает паузы,
артикуляционный — только время речи. Оба показывают число доверенных слов ASR в минуту.
Для пропуска смотри `speech_reason` или `articulation_reason`.
[Правило границ и подсчёта слов](docs/decisions/0040-speech-fragments.md).

Слой `measurements` добавляет `fragment_acoustics` в те же файлы, в том числе без `content`.
Строка фрагмента содержит исходные `start`/`end`, медианы кадров речи `rms_dbfs` и `f0_hz`,
а также разности с предыдущим фрагментом `delta_rms_db` и `delta_f0_hz`. `word_refs` содержит
индексы строк `word_prominence.value` с нуля. Значения слов сравнимы только внутри исходного
сегмента ASR. Причину пропуска смотри в поле `reason` или `*_reason`.
[Правила расчёта и ограничения](https://github.com/renidere/sound-scout-plugin/issues/225#issuecomment-7657387051).

При `asr.engine = "gigaam"` запрос `content` и `measurements` добавляет `pause_spans` в
`measurements[]`. Для этого положи локальный [vad.ckpt издателя GigaAM](https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/vad.ckpt)
в `asr.gigaam_model_dir` (MIT, 5 417 979 байт, SHA-256
`b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf`, [зависимости, §9](docs/dependencies.md#9-изолированный-runtime-gigaam-v4-rnn-t-219)).
Автозагрузки нет. GigaAM VAD обрабатывает всё моно 16 кГц на CPU с шагом 40 мс.
Пороги начала и конца речи — 0,5 и 0,35. Минимумы речи и тишины — по 0,1 с.
`value` содержит все внутренние разрывы между интервалами речи в секундах исходника.
Порог длительности выбирает потребитель. `[]` означает, что разрывов нет; `null` и `reason` —
что измерение недоступно, например из-за отсутствия весов. Границы приблизительны.
Точность на естественных паузах не проверена. Разрыв не доказывает дефект речи.
Для `speech_spans`, проверки ASR и нарезки длинного аудио используется Silero VAD.

ASR и GigaAM VAD делят общий лимит времени. Если до конца запроса осталось не больше 2 с,
worker пропускает загрузку модели VAD или расчёт вероятностей и указывает причину в `reason`.
Если уже начатый расчёт превысит общий лимит, worker может не успеть вернуть транскрипт.

Доверие к тексту ASR решает правило `suspect_hallucination`, а не вероятности слов: на цифровой
тишине модель отвечает уверенной выдуманной фразой. Доверенные и помеченные сегменты выбирает одна
функция `asr.trusted_segments(raw)`; помеченные попадают в `result.json` и `report.md` только как
интервалы `transcript.suspect_segments` с признаками и `certainty: "uncertain"`, без текста
(`docs/decisions/0005-asr-silence-hallucination.md`).

## Проверки

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest             # -m "not slow" — быстрый набор (~3 мин): без реальных моделей, долгого синтеза, сухого стека GPU и тестов от 0,8 с
```

Чистая установка, проверка истории на приватные данные и ресурсный профиль — `docs/environment.md`:
`scripts/clean-install-check.sh`, `scripts/scan-history.sh`, `scripts/profile.py`.

Тесты с маркером `slow` используют настоящую модель ASR из локального кэша Hugging Face
(`~/.cache/huggingface/hub`, без загрузки: нет модели — тест пропускается с причиной) и, для
проверки на реальной речи, путь к development-записи из `SOUND_SCOUT_DEV_AUDIO` (не задан —
пропуск). Эти тесты собирают конфигурацию сами и пишут smoke-receipt `asr`
(`asr.write_smoke_receipt`) только в свой временный `data_root`, даже при заданном
`SOUND_SCOUT_CONFIG`; в настоящий `data_root` его пишет `sound-scout smoke asr`. В
`asr/raw.json` записан класс модели, которая реально работала, и receipt для подменённой модели
отклоняется; контрактные тесты с заглушкой способность ASR не доказывают. Сырой транскрипт лежит в run-каталоге как `asr/raw.json` рядом с
`asr/model-receipt.json` (repo, revision, хеши файлов модели, версии пакетов) и после записи не
меняется; исправления — отдельный артефакт `transcript/corrected.json` со ссылкой на raw.

Те же проверки запускает CI (`.github/workflows/ci.yml`) на каждый push в `main`.
