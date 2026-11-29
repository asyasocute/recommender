# rym recommender

- в начале сессии читать `NOTES.md` (решения пользователя, техника rym, план, статус) и `README.md` (запуск, устройство).
- по ходу работы обновлять в `NOTES.md` статус и новые находки. не полагаться на контекст разговора.
- на rateyourmusic.com автоматически не ходить (решение 2026-11-28): оценки только из csv-экспорта. исключение (пользователь, 2026-11-29): страницу рекомендаций `/recommendations/<user>/release/` можно открыть одним запросом через её helium (`uv run --with playwright python` + локальный `fetch.py`, CDP :9222), только когда она просит; потом `uv run python -m recommender.rym_import` и пересборка пула.
- `cache/html/` — первоисточник по rym, не удалять. база `data/music.db` пересобирается через `uv run python -m recommender.sync --offline`.
- поменял `recommender/rym.py: parse_release` → увеличь `rym.PARSER_VERSION`.
- после правок кода сразу перезапускать сайт (`uv run python -m recommender.web`): иначе «обновить данные» на сайте пересоберёт пул старым кодом.
- изменения ранжирования / кандидатов проверять `uv run python -m recommender.evaluate albums` (удалить `data/eval_pools.json`, если менялась сборка пула) и источники — `... evaluate` (artist recall). не подгонять много весов под оценки: они шумные (±1.5 звезды).
