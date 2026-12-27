# BlindFlight — Промти для завершення проєкту (`PROMTS.md`)

Цей файл містить **системний промт**, стратегію роботи в **Cline + OpenRouter** та готові **покрокові промти** для кожного етапу з `PLAN.md`. Усе розраховано під бюджет **$10**.

---

## 1. Як працювати, щоб не спалити $10 за 20 хвилин

- **Інструмент:** **Cline** (у VS Code) через **OpenRouter API**.
- **НЕ кидай увесь репозиторій у кожен запит!** Вказуй через `@` лише ті файли, які реально потрібні для конкретного кроку (Cline автоматично не тягне все підряд, якщо ти явно передаєш контекст).
- **Стратегія моделей:**
  - **`DeepSeek V4 Flash`** (робоча конячка) — 80% задач: чернетки модулів, тести, реплей, документація, правки техборгу.
  - **`Claude Sonnet 5.6`** (снайпер) — 20% задач: критична математика (`CUSUM`/`χ²`), `pymavlink` + `ODOMETRY` + `EKF3`, легка `VO` під 2 ГБ RAM та фінальне рев'ю.
- **Рівень розсуджень (Reasoning Effort):**
  - `Low` — прості тести, чистка коду, `README.md`, `dem.py`.
  - `Medium` — більшість модулів (`rules.py`, `wind_est.py`, `replay.py`, `loop.py`, `fixes.py`).
  - `High` — тільки `stats.py` (CUSUM/χ²), `mav_in.py` (ODOMETRY/EKF3) і `vo.py` (оптимізація під Radxa 2GB).

---

## 2. Системний промт (вставити в Custom Instructions у Cline)

```text
Ти — Senior Robotics & UAV Software Engineer, який дописує проєкт BlindFlight (uahybrid).
Стек: Python 3.10–3.12, NumPy, pytest, ruff, mypy, pymavlink, opencv-python-headless.
Цільове залізо: Radxa Zero 3W (RK3566, 2GB RAM, Debian CLI без GUI) + Matek H743-Wing V3 (ArduPlane 4.5.7).

Жорсткі правила:
1. Пиши мінімальний, чистий, типізований код (type hints + docstrings). Жодних важких залежностей (ніякого ROS, PyTorch, YOLO).
2. НЕ ламай існуючі тести та публічні інтерфейси в src/uahybrid/.
3. Після створення чи зміни модуля ОБОВ'ЯЗКОВО пиши unit-тести в tests/ і запускай pytest, ruff check, mypy.
4. Не вигадуй неіснуючі файли чи функції. Якщо не вистачає контексту — прочитай конкретний файл.
5. Коли пояснюєш або редагуєш — будь максимально стислим, без води, щоб економити токени.
```

---

## 3. Покрокові промти

### Крок 1 — Техборг + підготовка (`DeepSeek V4 Flash`, Reasoning: `Low`)
- **Контекст (Cline):** `@src/uahybrid/maps.py`, `@src/uahybrid/world.py`, `@PLAN.md`
- **Орієнтовна вартість:** `~$0.15`
- **Промт:**
```text
Виконай техборг із PLAN.md:
1. У src/uahybrid/maps.py переведи імпорт matplotlib у лінивий (всередині функцій, де він реально викликається), щоб модуль можна було імпортувати на Radxa без matplotlib.
2. У src/uahybrid/world.py додай TTL (час життя спостереження) для BeliefMap і перевір відсутність зайвих алокацій у LOS-циклі.
3. Перевір, щоб ruff check, mypy src і існуючі тести (test_maps.py, test_world.py) проходили зелено.
```

---

### Крок 2 — `integrity/rules.py` + `integrity/wind_est.py` (`DeepSeek V4 Flash`, Reasoning: `Medium`)
- **Контекст:** `@src/uahybrid/wind.py`, `@src/uahybrid/drift3d.py`, `@src/uahybrid/config.py`
- **Орієнтовна вартість:** `~$0.30`
- **Промт:**
```text
Створи модулі:
1. src/uahybrid/integrity/__init__.py
2. src/uahybrid/integrity/rules.py — L0 детектор цілісності (dataclass Config + IntegrityVerdict):
   - перевірка розбіжності |ground_speed - airspeed_expected| > threshold;
   - виявлення різких стрибків позиції (spoofing jump);
   - деградація C/N0 або кількості супутників;
   - окремий стан AIRSPEED_UNHEALTHY (забита трубка Піто, не плутати зі спуфінгом).
3. src/uahybrid/integrity/wind_est.py — онлайн-оцінювач вітру з (ground_velocity - airspeed_vector) до втрати GNSS, з методом freeze() для переходу в dead-reckoning і поступовим ростом sigma_wind.
4. Напиши tests/test_integrity_rules.py та tests/test_wind_est.py (всі крайні випадки). Прожени pytest, ruff, mypy.
```

---

### Крок 3 — `integrity/stats.py` (`Claude Sonnet 5.6`, Reasoning: `High`)
- **Контекст:** `@src/uahybrid/integrity/rules.py`, `@src/uahybrid/integrity/wind_est.py`, `@src/uahybrid/drift3d.py`
- **Орієнтовна вартість:** `~$0.90`
- **Промт:**
```text
Створи src/uahybrid/integrity/stats.py — статистичний L1 детектор (CUSUM + χ²) для виявлення спуфінгу та повільного відтягу GNSS на основі інновацій (різниця вектора швидкості GNSS і вектора повітряна швидкість + оцінений вітер).
Вимоги:
- Чистий NumPy/stdlib, стан серіалізується.
- Чітко розділяти нормальний порив вітру (короткий сплеск) і систематичний відтяг.
- Повертати score, alarm (bool), kind ("ok" | "drift" | "jump").
- Напиши tests/test_integrity_stats.py зі сценаріями: нормальний політ з вітром, різкий стрибок, повільний відтяг 1.5 м/с. Прожени pytest, ruff, mypy.
```

---

### Крок 4 — `dem.py` + AGL-залежність у `ua3d.py` + бенчмарк (`DeepSeek V4 Flash`, Reasoning: `Medium`)
- **Контекст:** `@src/uahybrid/terrain.py`, `@src/uahybrid/geo.py`, `@src/uahybrid/planners/ua3d.py`
- **Орієнтовна вартість:** `~$0.40`
- **Промт:**
```text
1. Створи src/uahybrid/dem.py: завантаження реального DEM (NumPy/GeoTIFF через опційний rasterio, з fallback на npz/csv) у HeightMap з terrain.py.
2. У src/uahybrid/planners/ua3d.py додай опційну підтримку AGL-залежного capture_m для Landmark (зберігаючи зворотну сумісність з тестами).
3. Створи experiments/bench_ua3d.py для заміру часу та пам'яті ua3d.py на сітці 200×200; збережи звіт у results/bench_ua3d.md.
4. Напиши tests/test_dem.py і прожени pytest, ruff, mypy.
```

---

### Крок 5 — `runtime/mav_in.py` (`Claude Sonnet 5.6`, Reasoning: `High`)
- **Контекст:** `@src/uahybrid/drift3d.py`, `@src/uahybrid/integrity/rules.py`
- **Орієнтовна вартість:** `~$1.20`
- **Промт:**
```text
Створи src/uahybrid/runtime/mav_in.py на pymavlink для роботи з ArduPlane 4.5.7 (Matek H743-Wing V3) по UART/UDP:
1. Підключення з авто-reconnect і моніторингом таймауту HEARTBEAT.
2. Парсинг ATTITUDE, GLOBAL_POSITION_INT, VFR_HUD, GPS_RAW_INT, EKF_STATUS_REPORT у типізовані dataclass.
3. send_global_origin(lat, lon, alt) — SET_GPS_GLOBAL_ORIGIN для холодного старту без GPS.
4. send_odometry(pos_ned, vel_ned, quat, pos_cov_diag, quality, reset_counter) — повідомлення ODOMETRY (frame_id=MAV_FRAME_LOCAL_FRD/BODY_FRD, індекси коваріації 0, 6, 11, 15, 18, 20; quality=-1 при Fallback; інкремент reset_counter при скиданні на маяку).
5. set_ekf_source_set(source_set: int) — MAV_CMD_SET_EKF_SOURCE_SET (42007).
6. send_beacon_fix(lat, lon, sigma_m, ts_ms) — COMMAND_INT у MAV_FRAME_GLOBAL (param3=sigma_m, z=NaN).
Напиши tests/test_mav_in.py з mock-з'єднанням (без реального FC). Прожени pytest, ruff, mypy.
```

---

### Крок 6 — `runtime/replay.py` + `runtime/loop.py` (`DeepSeek V4 Flash`, Reasoning: `Medium`)
- **Контекст:** `@src/uahybrid/runtime/mav_in.py`, `@src/uahybrid/integrity/rules.py`, `@src/uahybrid/integrity/stats.py`, `@src/uahybrid/drift3d.py`
- **Орієнтовна вартість:** `~$0.45`
- **Промт:**
```text
1. Створи src/uahybrid/runtime/replay.py — детерміноване програвання подій із JSONL або ArduPilot .bin (через pymavlink.DFReader) у єдиному форматі TelemetryEvent.
2. Створи src/uahybrid/runtime/loop.py — головний цикл із CLI (--mode shadow | advisory | replay --input ... --config ...):
   - об'єднує TelemetryEvent -> wind_est -> integrity (L0+L1) -> DriftTracker -> опціонально ODOMETRY / beacon fix.
   - пише компактний JSONL-лог рішень.
   - містить watchdog (при зависанні не шле сміття в FC).
3. Напиши tests/test_replay.py та tests/test_loop.py. Прожени pytest, ruff, mypy.
```

---

### Крок 7 — `vision/vo.py` (`Claude Sonnet 5.6`, Reasoning: `High`)
- **Контекст:** `@src/uahybrid/drift3d.py`
- **Орієнтовна вартість:** `~$1.10`
- **Промт:**
```text
Створи src/uahybrid/vision/vo.py — ультралегку 2D візуальну одометрію під Radxa Zero 3W (RK3566, 2GB RAM, opencv-python-headless):
1. Швидкий деінтерлейс CVBS + переведення в 320×240 grayscale.
2. goodFeaturesToTrack + calcOpticalFlowPyrLK (обмежена кількість точок, нуль витоків пам'яті).
3. Оцінка зміщення (dx, dy) + метрика якості картинки quality (0..100 або -1 при темноті/воді/відсутності текстури для перемикання VO -> Fallback).
4. Ціль: мінімальна пам'ять (<100 МБ для буферів) та 15–30 FPS на 1 ядрі ARM A55.
5. Напиши tests/test_vo.py (синтетичний зсув текстури, чорний кадр -> Fallback, однорідна сіра картинка -> Fallback). Прожени pytest, ruff, mypy.
```

---

### Крок 8 — `vision/calib.py`, `vision/matcher.py`, `vision/fixes.py` (`DeepSeek V4 Flash`, Reasoning: `Medium`)
- **Контекст:** `@src/uahybrid/vision/vo.py`, `@src/uahybrid/drift3d.py`
- **Орієнтовна вартість:** `~$0.50`
- **Промт:**
```text
1. Створи src/uahybrid/vision/calib.py — калібрування камери по шахівниці + збереження/завантаження матриці K і коефіцієнтів дисторсії у YAML/JSON.
2. Створи src/uahybrid/vision/matcher.py — зіставлення кадр ↔ патч маяка через ORB/AKAZE з RANSAC homography; метод should_search(dist_to_beacon, r_err, capture_m) щоб не вантажити CPU поза зоною маяка.
3. Створи src/uahybrid/vision/fixes.py — формує Fix(sigma_xy, "landmark") та перевіряє узгодженість через drift3d.py (відхиляє хибні збіги поза r_err).
4. Напиши tests/test_vision_fixes.py. Прожени pytest, ruff, mypy.
```

---

### Крок 9 — `README.md`, `experiments/exp_real_drift.py`, фінальне рев'ю (`DeepSeek V4 Flash` + точково `Claude Sonnet 5.6`)
- **Контекст:** `@README.md`, `@PLAN.md`, `@src/uahybrid/`
- **Орієнтовна вартість:** `~$0.75` (`$0.25` Flash + `$0.50` Sonnet на фінальне рев'ю)
- **Промт (для `DeepSeek V4 Flash`, Reasoning: `Low`):**
```text
1. Створи experiments/exp_real_drift.py для оцінки реальних sigma_heading, sigma_scale, sigma_wind за віртуальними відключеннями GNSS у .bin логах.
2. Онови README.md: прибери неправдиві твердження про готовий rust/ua_core (познач як planned/optional), додай розділ про 3D-ядро, філософію 200 км маяк-до-маяка, VO + Fallback, pymavlink та бюджет Radxa Zero 3W 2GB.
3. Прожени фінальні команди: ruff check src tests experiments tools && mypy src && pytest -v.
```

---

## 4. Підсумок бюджету (OpenRouter = $10.00)

| Етап | Модель | Reasoning | Орієнтовна витрата |
| :--- | :--- | :---: | :---: |
| Крок 1 (техборг) | `DeepSeek V4 Flash` | `Low` | `$0.15` |
| Крок 2 (`rules.py`, `wind_est.py`) | `DeepSeek V4 Flash` | `Medium` | `$0.30` |
| Крок 3 (`stats.py` — CUSUM/χ²) | `Claude Sonnet 5.6` | `High` | `$0.90` |
| Крок 4 (`dem.py`, `ua3d` bench) | `DeepSeek V4 Flash` | `Medium` | `$0.40` |
| Крок 5 (`mav_in.py` — `ODOMETRY`) | `Claude Sonnet 5.6` | `High` | `$1.20` |
| Крок 6 (`replay.py`, `loop.py`) | `DeepSeek V4 Flash` | `Medium` | `$0.45` |
| Крок 7 (`vo.py` під Radxa 2GB) | `Claude Sonnet 5.6` | `High` | `$1.10` |
| Крок 8 (`calib`, `matcher`, `fixes`) | `DeepSeek V4 Flash` | `Medium` | `$0.50` |
| Крок 9 (`exp_real_drift`, `README`, рев'ю) | `Flash` + `Sonnet 5.6` | `Low`/`Med` | `$0.75` |
| **Разом по плану** | | | **`~$5.75`** |
| **Резерв на фікси багів / SITL-дебаг** | `Sonnet 5.6` / `Flash` | | **`~$4.25`** |
| **ЗАГАЛЬНИЙ БЮДЖЕТ** | | | **`$10.00`** |