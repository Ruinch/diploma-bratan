# Эксперимент, который проверяет именно Bayesian uncertainty

Статус: **метод проверен и применён в завершённом предварительном опыте с метками источников**: [результаты](../exploratory/README.md). Обучение по независимо проверенному prospective release ещё не выполнено. Требования этого runner и зафиксированные результаты v1 сохранены; метки источника и oracle не считаются независимой человеческой разметкой.

Основной исследовательский вопрос: помогает ли приближённый Bayesian posterior находить ошибки и неизвестные атаки лучше обычной максимальной вероятности класса при приемлемой нагрузке на человека и времени обработки? Отрицательный ответ — допустимый результат диплома. Высокий F1 сам по себе этот вопрос не решает.

## Точные классы

Основные метки — `normal`, `sqli`, `xss`, `command_injection`, `path_traversal`. Общая метка RCE не доказывает Command Injection: выполнение PHP после загрузки, log4j и шаблонная инъекция имеют иной механизм. File Inclusion не доказывает Path Traversal. В основной набор такие случаи попадают только после проверки конкретного механизма в доступных полях и контекста приложения.

`mixed_attack`, `other_attack`, `ambiguous`, `not_observable` — отдельные аудиторские метки. Неоднозначный запрос не становится автоматически нормальным. Два человека независимо оценивают запросы; спорные случаи разрешает третий. Подтверждение уязвимости приложением или oracle полезно как evidence, но не заменяет этих людей.

## Сравнение

Все три основные модели получают **одну и ту же числовую матрицу**: char TF-IDF → SVD → нормализация. Словарь и преобразования обучаются только на fit. Сильная простая модель — gradient boosted trees. Компактная обычная — multinomial softmax MAP. Bayesian-версия — full-covariance Laplace около **этой же MAP-точки**.

В `bayesian_softmax.py` явно определён отрицательный log posterior:

`sum_i weight_i * (-log p(y_i | x_i, W)) + 0.5 * sum_j prior_precision_j * W_j²`.

В основном опыте все веса равны единице. Proper Gaussian prior применяется и к весам, и к intercept; Hessian считается для той же функции, включая ковариации между классами и признаками. Это устраняет неоднозначность соглашений библиотечного MAP и добавленного posterior. Class-balanced weights разрешены только как отдельно обозначенный generalized/power posterior. Они меняют целевую вероятность и не должны скрываться под обычным likelihood.

Для одного банка posterior draws сохраняются средняя вероятность, predictive entropy, expected conditional entropy и MI. Основное сравнение MI и `1-max probability` использует **одни Bayesian predictions**; иначе улучшение классификатора можно спутать с улучшением ранжирования сомнений. Дополнительно считаются calibrated max probability и max probability обычной модели. Temperature scaling действует на predictive mean, исходный MI не выдаётся за калиброванную вероятность ошибки.

Высокий MI — неопределённость параметров внутри этой приблизительной модели. Он не удостоверяет, что любая неизвестная атака будет обнаружена, и не доказывает неоднозначность истинной метки.

Posterior здесь относится к параметрам компактного softmax при фиксированном feature pipeline. Неопределённость самого словаря/проекции и ошибку неверной модели он не охватывает; это явно ограничивает интерпретацию.

Плановое правило практической пользы фиксируется до нового обучения: calibration review budget 20%; снижение accepted error rate от MI минимум на **2 процентных пункта** против `1-max` той же Bayesian-модели и paired group 95% CI, исключающий нулевое улучшение; полный HTTP/audit p95 не выше **50 мс**, с указанием оборудования и отношения задержки Bayesian/MAP. Это исследовательские/инженерные цели, ещё не утверждённая владельцем приложения политика. Реальная нагрузка на человека на final обязательно показывается: одинаковая цель на calibration не гарантирует одинаковую нагрузку при переносе. In-process benchmark не объявляет пройденным gate полного HTTP/audit пути.

Стоимость missed attack 10/100/1000, false alarm 1 и review 0,1 задаёт только иллюстративный анализ чувствительности. У человека неизвестна вероятность исправления решения; referral не выдаётся за гарантированное исправление ошибки. Если эффект и приемлемый overhead не подтверждаются, вывод — «практическая польза не показана», без подбора удобных порогов на final.

## Разделение и достаточность

[protocol.json](protocol.json) — будущий протокол, который нужно зафиксировать **до** обучения на независимой разметке. Fit, selection и calibration не делят точные/близкие payload lineage и collection/session components. Они могут использовать одно приложение с разными компонентами; это честно обозначается как проверка внутри приложения. Хотя бы одно свежее приложение полностью остаётся для final. Подстановка URL или чисел не считается новым семейством.

Число template lineage и число приложений — разные условия. Пять семейств могут быть внутри одного приложения; объединение целого приложения в один split component не должно одновременно требовать пять таких компонентов от того же приложения. Плановые минимумы в протоколе реалистичны для сбора, но не гарантируют статистическую мощность. Если класс не получает надёжной поддержки, его результат обозначается exploratory или исключается из основного утверждения с явным ограничением.

Свежие final labels хранятся у оценщика до фиксации моделей всех seed, температур и порогов. Старые ModSec-WP/ATRDF3 и уже просмотренный ATRDF4 пригодны для разработки и исторического сравнения, не как новый закрытый final test.

## Что уже проверено

```powershell
.venv/Scripts/python.exe -m unittest practice.research.test_research -v
```

Численные проверки используют **искусственные массивы** и ничего не доказывают о веб-атаках. Они сравнивают gradient/Hessian с конечными разностями, posterior sample covariance с inverse Hessian, нулевую covariance с обычным MAP и проверяют независимость predictions от размера batch. Дополнительно проверяются честная обработка равных uncertainty scores и то, что referral не объявляется исправленной человеком ошибкой.

`comparison.py` реализует общий feature pipeline, selection без final labels, отдельную temperature calibration, зафиксированные пороги review, оценку вероятностей/ошибок и задержек. `measures.py` содержит paired cluster bootstrap; интервалы при малом числе независимых групп прямо помечаются exploratory. Время полного in-process пути включает JSON, валидацию, обработку текста, prediction, calibration и decision, но явно исключает сеть, audit disk I/O, очереди и cold start. Для прикладной HTTP-демонстрации эти части измеряются отдельно.

Для обучения через `practice.research.run` требуется замороженный release независимо проверенных данных и свежего закрытого final. Отдельный `practice.exploratory.run` уже выполнил `Comparison.fit` на метках источников и явно обозначает такие результаты предварительными. Они не считаются независимо размеченным опытом.

После относительной остановки L-BFGS добавлено ограниченное Newton-уточнение той же posterior objective с прежним строгим порогом gradient `1e-4`. Оно исправляет численную остановку, не меняет likelihood, prior или posterior Hessian. Поправка сделана до успешного обучения и оценки нового holdout; regression-проверка входит в 12 численных тестов.

## Запуск после настоящей независимой проверки

Сначала куратор создаёт release по [release.template.json](release.template.json) и фиксирует SHA256 протокола/всех файлов. Development JSONL содержит `request_id`, `method`, `url`, `body`, `label`, `source_id`, `application_id`, `split_component_id`, `template_lineage_id`, `collection_session_id`, `review_status`, два `reviewer_ids` и `label_evidence`; при разрешении разногласий — отдельный `adjudicator_id`. Final inputs содержат только вход/происхождение/группы, без меток. Final labels — отдельный файл `request_id,label`, SHA256 которого заранее сообщает оценщик.

```powershell
.venv/Scripts/python.exe -m practice.research.run check --release path/to/release.json
.venv/Scripts/python.exe -m practice.research.run fit --release path/to/release.json --out practice/research/runs/run_001
.venv/Scripts/python.exe -m practice.research.run evaluate --run practice/research/runs/run_001 --labels path/held_by_evaluator/final_labels.jsonl
```

`check` отвергает пустые/одиночные human reviews, отсутствие evidence/adjudication, недостаточную поддержку, изменённые файлы, повторные входы, cross-role component/lineage/session overlap и старый источник в final. Эти проверки подтверждают целостность записанного протокола, **не честность людей**: куратор отвечает за фактическую независимость и происхождение данных.

`fit` сохраняет три seed-модели и hash lock. `evaluate` сначала сохраняет predictions всех seed и только затем читает final labels; повторный запуск заблокирован файлом начала оценки. Уже открытый test не превращается в свежий от смены имени. Нехватка final class/template support отдельно помечается в отчёте. Если оценка прервана, сохраняется запись начала и материалы для разбора; автоматического повторного подбора нет.

Для отдельной sealed unknown attack имеется `Comparison.evaluate_novelty`: AUROC относительно всех известных запросов **и отдельно известных атак**, workload на normal и recall направления неизвестной атаки с теми же calibration thresholds. Это API для отдельного зафиксированного сбора, а не выполненный результат. Если атака видна только в исключённых заголовках, её нельзя объявить обнаруживаемой из `method, URL, body`.

## Основания метода

Laplace как posterior approximation и выбор структуры covariance: [Daxberger et al., Laplace Redux, 2021](https://arxiv.org/abs/2106.14806). MI между prediction и posterior parameters: [Gal, Islam and Ghahramani, Deep Bayesian Active Learning, 2017](https://arxiv.org/abs/1703.02910). Соглашения `class_weight` и multinomial likelihood библиотечного baseline: [официальная документация LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). Эти источники мотивируют метод; перенос их результатов на текущие HTTP-данные требует собственного эксперимента.
