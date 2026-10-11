# Выполненное обучение пяти классов

**Обучены и проверены три модели для seeds 17, 42 и 73.** Классы: Normal, SQL Injection, XSS, OS Command Injection и Path Traversal. Это завершённый предварительный эксперимент с метками источников: независимых человеческих проверок **0**, свежего закрытого финального теста **нет**, автоматическая блокировка выключена.

Основной запуск: `runs/source_run_002/`. Его результаты и контрольные хеши сохранены в `reports/`; все три комплекта весов — в `../artifacts/source_exploratory_seed17.joblib`, `source_exploratory_seed42.joblib` и `source_exploratory_seed73.joblib`. Seed **17 выбран заранее** для прототипа и графиков; он не выбирался по лучшей оценке.

## Данные и сравнение

[DATA.md](DATA.md) описывает источники, исключения, классы и размеры каждой роли. Заморожены **25 425 уникальных запросов**: fit 12 570, selection 5 270, calibration 3 665, диагностическая проверка 3 920. Между ролями нет пересечений точных запросов и эвристических компонентов. Первые 284 запроса слепой разметки и их связанные компоненты исключены из обучения; ответы проверяющего не читаются.

В каждом seed все три модели получают **одну и ту же матрицу признаков**: только `method`, `url`, `body` → символьный TF-IDF 2–5 грамм, `min_df=2`, до 50 000 признаков → SVD32 → L2-нормализация. Словарь и проекция обучаются только на fit. Версия представления меняется между seeds, но внутри каждого seed одинакова для сравниваемых моделей.

- **Сильная простая модель:** деревья с градиентным бустингом на той же компактной матрице; число листьев выбирается на selection.
- **Компактная обычная модель:** multinomial softmax MAP с явно заданным Gaussian prior на все коэффициенты, включая intercept.
- **Bayesian-версия:** полное ковариационное приближение Лапласа вокруг **того же MAP**, с той же суммарной невзвешенной likelihood и prior; 128 сохранённых выборок параметров. Межклассовые и межпризнаковые связи в Hessian сохранены.

Общая prior precision выбирается на selection. Температуры вероятностей и пороги передачи на проверку фиксируются на calibration. Прогнозы всех seeds сохранены до чтения отдельного файла диагностических меток. Этот порядок не превращает исторические метки в свежий финальный тест.

## Полученные результаты

Macro-F1 на исторической диагностической проверке:

| Seed | Бустинг | Обычная MAP | Bayesian |
|---|---:|---:|---:|
| **17** | **0,8588** | 0,7950 | 0,7956 |
| 42 | **0,9111** | 0,8320 | 0,8251 |
| 73 | **0,8844** | 0,8284 | 0,8159 |

**Преимущество Bayesian uncertainty здесь не подтверждено.** Для одинаковых Bayesian-прогнозов mutual information (MI) хуже обычного `1 − max p` ранжирует ошибки: error-AUROC **0,847–0,868 против 0,902–0,910**. При одинаковых 80% автоматических решений доля ошибок у MI выше на **2,74–3,25 процентного пункта**. Для seed 17: 7,43% против 4,66%; условный 95% bootstrap-интервал разницы **+1,85…+3,47 п.п.** Эти интервалы получены по эвристическим компонентам и не доказывают независимость генераторов или приложений.

При порогах, зафиксированных на calibration, фактическая нагрузка на человека отличается: seed 17 передаёт 22,02% запросов по MI и 23,93% по максимальной вероятности; ошибки среди принятых решений составляют 6,77% и 3,76%. Поэтому эти две рабочие точки не являются сравнением при строго одинаковой нагрузке. Передача человеку не означает, что человек уже исправил ошибки.

Калибровка измерена отдельно: NLL, Brier, ECE и заполненные reliability bins до/после temperature scaling доступны в [results.json](reports/results.json). Например, seed 17 Bayesian ECE на исторической проверке — 0,0111 до и 0,0182 после scaling. Калибровка на исходных данных не гарантирует калибровку при переносе.

### Перенос и исключённая атака

- **Четыре локальных приложения**, 120 уникальных ранее просмотренных запросов с метками генератора и подтверждениями поведения: Bayesian macro-F1 **0,337–0,371**. Recall Command Injection и XSS равен нулю; **12 из 36 атак** предсказаны как normal во всех seeds. Это маленькая стресс-проверка, а не свежий закрытый финальный тест.
- **ATRDF3:** отдельно проверены 6 000 normal, 2 000 SQLi и только 3 XSS; generic RCE не переименовывается в Command Injection. Для seed 17 recall normal — 64,85%, SQLi — 26,30%, XSS — 2 из 3. Отсутствующие Command Injection/Path Traversal не позволяют оценить перенос всех пяти классов. Сохранённый `macro_f1` использует фиксированные пять выходов; отдельно читать поддержку и метрики присутствующих классов.
- **Log Forging**, исключённый из обучения: 1 626 ATRDF-запросов с видимыми признаками перевода строки. Для seed 17 MI передаёт 99,57% этой атаки, но также 91,02% известных запросов; AUROC неизвестная атака против известных атак — **0,235**. Высокая передача сама по себе не показывает полезное распознавание новизны. Здесь одно семейство генератора и ранее открытый источник.
- **WAF Comparison Project**, 7 322 предполагаемых обычных запроса из семи коллекций посещений: Bayesian ложные тревоги **35,07% / 18,16% / 20,92%** для seeds 17/42/73. Это проверка normal-трафика, не многоклассовый тест и не семь независимых способов сбора.

### Время обработки

[benchmark_http.json](reports/benchmark_http.json) фиксирует локальное измерение seed 17: p95 обычной модели **11,46 мс**, Bayesian **12,11 мс**; отношение **1,057**. Путь включает JSON, loopback HTTP, обработку текста, одну выбранную модель, калибровку/решение, ответ и синхронную запись аудита с flush в кеш ОС. Измерены 120 запросов × 3 повтора для каждого варианта.

Запуск сервера/загрузка модели, холодный старт, внешний интернет, конкурентная очередь и `fsync` не измерены. На том же компьютере одновременно строился bootstrap-отчёт; это предварительный локальный замер. Среда и условия записаны внутри benchmark-файла. Небольшая измеренная надбавка времени не компенсирует отсутствие показанного выигрыша MI.

## Границы выводов

Метки издателя и application oracle не являются независимой человеческой разметкой. Class quotas и ограничение размера компонентов меняют распространённость классов. XSS представлен лишь **2** примерами на selection, **7** на calibration и **20** на диагностической проверке; большая исходная группа сохранена целиком в fit.

XSS встречается только в ModSec-WP, Command Injection/Path Traversal — только в SR-BH2020. Normal/SQLi есть в обоих источниках глобально, но fit содержит лишь 23 ModSec normal и 21 ModSec SQLi; calibration ModSec SQLi отсутствует. Источник может быть распознаваем по самому запросу. Аудит этой зависимости и отдельные оценки по источникам сохранены в `source_controls`.

Группы эвристические; неизвестные зависимости сессий и генераторов могут сохраниться. SR-BH2020 собран в 2020 году, коллекции WCP — в 2024; выпуск ModSec-WP опубликован в 2026 году. Внешние примеры были просмотрены раньше оценки. Три seeds показывают вариацию алгоритма на одних данных, а не три независимых выборки трафика. MI отражает неопределённость параметров выбранного приближения и не является вероятностью ошибочного ответа.

Гейт перспективного эксперимента `../research/run.py` сохранён: для него по-прежнему нужны независимо проверенные метки, достаточное разнообразие семейств и закрытое свежее приложение. Этот предварительный запуск не обходит его.

## Проверить сохранённый результат и запустить прототип

Команды выполняются из корня репозитория с Python **3.13.15** и зависимостями из `practice/requirements.lock.txt`:

```powershell
.venv/Scripts/python.exe practice/exploratory/verify_release.py
.venv/Scripts/python.exe -m practice.exploratory.plot_results --results practice/exploratory/reports/results.json --output-dir practice/derived/exploratory/plots_reproduction
```

Для сервера используйте собственный сохранённый артефакт и полный SHA256 из отдельного model lock:

```powershell
$primaryModelSha = (Get-Content practice/exploratory/reports/model_lock.json -Raw | ConvertFrom-Json).artifacts.'17'.sha256
.venv/Scripts/python.exe -m practice.exploratory.runtime serve --model practice/artifacts/source_exploratory_seed17.joblib --sha256 $primaryModelSha --head bayesian --audit practice/derived/exploratory/runtime_audit_new.jsonl --port 8780
```

`POST http://127.0.0.1:8780/predict` принимает ровно три строковых поля: `method`, `url`, `body`. Ответ содержит метку, вероятности, uncertainty, решение о проверке, идентификатор модели и статус `source_label_exploratory`. Блокировка выключена. Существующий журнал не перезаписывается; продолжение своего журнала требует `--resume-audit`.

Повторить локальное измерение можно в новом каталоге:

```powershell
.venv/Scripts/python.exe -m practice.exploratory.runtime benchmark --model practice/artifacts/source_exploratory_seed17.joblib --sha256 $primaryModelSha --queue practice/derived/lab/review_requests.jsonl --output-dir practice/derived/exploratory/benchmark_reproduction --max-requests 120 --repeats 3 --warmup 10
```

## Повторить подготовку, обучение и оценку

Нужны исходные локальные кандидаты SR-BH2020, агрегированный ModSec-WP, первая blind queue, ATRDF3, lab oracle и normal-кандидаты WCP. Большие исходные файлы не включены в Git; порядок получения — в `../sources/README.md` и `../README.md`. Старые role/run-файлы не заменяются: ниже используются новые выходные каталоги.

```powershell
.venv/Scripts/python.exe practice/exploratory/prepare.py --output practice/derived/exploratory/source_roles_reproduction
.venv/Scripts/python.exe -m practice.exploratory.prepare_atrdf_probe --source practice/derived/dataset_3_train.json --out practice/derived/exploratory/atrdf_probe_reproduction.jsonl
.venv/Scripts/python.exe -m practice.exploratory.run fit --data-dir practice/derived/exploratory/source_roles_reproduction --out practice/exploratory/runs/reproduction_001
.venv/Scripts/python.exe -m practice.exploratory.run evaluate --run practice/exploratory/runs/reproduction_001 --lab practice/derived/lab/oracle_records.jsonl --atrdf practice/derived/exploratory/atrdf_probe_reproduction.jsonl --wcp practice/derived/new_sources/wcp_benign/request_candidates.jsonl
.venv/Scripts/python.exe -m practice.exploratory.plot_results --results practice/exploratory/runs/reproduction_001/results.json --output-dir practice/derived/exploratory/figures_reproduction
```

Для сопоставимой локальной нагрузки задайте перед запуском `$env:OMP_NUM_THREADS='1'`, `$env:OPENBLAS_NUM_THREADS='1'`, `$env:MKL_NUM_THREADS='1'`. Точное время зависит от компьютера и фоновой нагрузки. Повторное обучение не даёт право подбирать параметры по уже полученным диагностическим или внешним результатам.

## Зафиксированные материалы и исправление отчёта

`release_evidence.json` и `verify_release.py` проверяют целостность сохранённых весов, кода, результатов, рисунков и связей manifest-файлов. Они не восстанавливают исходные данные, не перепроверяют исходные байты прогнозов и не сертифицируют качество разметки. В `reports/` находятся `results.json`, `prepare_report.json`, `data_lock.json`, `model_lock.json`, `probe_lock.json`, `atrdf_probe_audit.json`, `reporting_repair.json`, `benchmark_http.json`. В `figures/` сохранены PNG/PDF графиков калибровки и «доля автоматических решений — доля ошибок».

Численная устойчивость вычислений исправлена с сохранением целевой MAP-функции **до** успешного `source_run_002`. Исходный runner этого обучения сохранён точными байтами в `frozen_training_runner.py`. При завершении отчёта исправлены чтение JSONL со строковыми Unicode-разделителями и индексация bootstrap callback. `reporting_repair.json` фиксирует, что **веса, признаки, температуры, пороги и сохранённые прогнозы не изменены**, повторного подбора не было. `--resume-report` предназначен только для завершения прерванного отчёта из проверенных сохранённых прогнозов; завершённые результаты не перезаписываются.
