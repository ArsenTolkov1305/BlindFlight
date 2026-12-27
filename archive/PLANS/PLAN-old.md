# UA-Hybrid / BlindFlight — Фінальний план завершення (`PLAN.md`)

**Оновлено:** 2026-12-25  
**Мета:** Повністю завершити, протестувати, задокументувати та підготувати до захисту МАН і реальних польотів автономну навігацію без GPS (маршрут **до 200 км маяк-до-маяка** зі скиданням дрейфу).

## Філософія польоту (200 км маяк-до-маяка)
На 200 км dead-reckoning «по прямій» накопичує кілометри похибки. Маршрут будується як ланцюг відрізків **маяк → маяк** (`src/uahybrid/planners/ua3d.py`).
- **Між маяками:** польотник (`EKF3`, `ArduPlane 4.5.7`) тримає курс і висоту, а бортовий комп'ютер (`Radxa Zero 3W 2GB`) паралельно рахує легку візуальну одометрію (**VO** на `320×240 grayscale`) + `drift3d.py`.
- **Fallback (ніч / вода / туман):** коли текстура зникає, VO виставляє `quality = -1`, і система автоматично переходить на dead-reckoning (курс + Піто + заморожений вектор вітру).
- **Над маяком (скидання дрейфу):** `ORB/AKAZE`-зіставлення вмикається **тільки** всередині зони очікуваного маяка (`dist < r_err + capture_m`). Якщо збіг проходить гейтинг за `r_err`, дрейф скидається в нуль (`ODOMETRY` з інкрементом `reset_counter` або `COMMAND_INT` у `MAV_FRAME_GLOBAL`).

## Залізо
- **Вже є:** Fixed-wing (~1 м, ≤1 кг), `Matek H743-Wing V3` (`ArduPlane 4.5.7`), `HGLRC M100-5883` (u-blox M10 + компас), `Caddx Ratel Pro` (CVBS), АКБ `6S 2200 мА·год`.
- **Докупити:** `Matek ASPD-4525` (I2C, Піто), `Radxa Zero 3W 2GB RAM` (RK3566, 4× Cortex-A55), microSD 32 ГБ+ A1/A2, окремий BEC `5 В / 3 А` (≥8S) або шина `Vx` (8 А), USB 2.0 UVC-захоплювач CVBS + Y-розгалужувач, USB-UART 3.3 В.
- **ОС на Radxa:** офіційний **Radxa Build / Debian CLI** (без GUI, гарантований UART без ручного налаштування device tree).

---

## 0. Вже готово в репозиторії
- **2D ядро:** `astar.py`, `ua_astar.py`, `ua_astar_rs.py`, `drift.py`, `inflate.py`, `maps.py`, `metrics.py`, `shield.py`, `sim.py`, `config.py`.
- **3D ядро:** `wind.py`, `drift3d.py`, `terrain.py`, `geo.py`, `world.py`, `smooth.py`, `planners/ua3d.py`.
- **Інструменти та CI:** `tools/bench_board.py`, `experiments/*`, **16 тестових файлів** у `tests/`, `.github/workflows/ci.yml`.

---

## 1. Фаза M1 — Софт-ядро, цілісність та техборг (Ноутбук)
- [ ] **`src/uahybrid/integrity/rules.py`** — L0 правила: розбіжність ground speed vs airspeed, стрибки координат, деградація `C/N0`, стан `airspeed unhealthy`.
- [ ] **`src/uahybrid/integrity/stats.py`** — L1 статистика: `CUSUM` / $\chi^2$-детектор спуфінгу та повільного відтягу.
- [ ] **`src/uahybrid/integrity/wind_est.py`** — онлайн-оцінювач вітру з `(GNSS + airspeed)` до втрати сигналу із заморожуванням та нарощуванням $\sigma_{\text{wind}}$ після.
- [ ] **`src/uahybrid/integrity/__init__.py`** — чистий експорт.
- [ ] **`src/uahybrid/dem.py`** — завантаження реального DEM (GeoTIFF / SRTM) у `HeightMap` + прив'язка `Landmark.capture_m` у `ua3d.py` до AGL.
- [ ] **Техборг:**
  - [ ] `src/uahybrid/maps.py`: перевести `matplotlib` у лінивий імпорт (щоб не тягнути на Radxa).
  - [ ] `src/uahybrid/world.py`: TTL і коректний LOS-цикл для `BeliefMap`.
  - [ ] `experiments/bench_ua3d.py`: замір швидкості `ua3d.py` на сітці `200×200`, зберегти у `results/bench_ua3d.md`.
  - [ ] Почистити корінь від кешу/архівів (`.mypy_cache/`, `.pytest_cache/`, `.ruff_cache/`, `.idea/`, `BlindFlight-backup.zip` поза Git).

---

## 2. Фаза M2 — MAVLink (`pymavlink`) та Replay (`src/uahybrid/runtime/`)
- [ ] **`src/uahybrid/runtime/mav_in.py` (`pymavlink`):**
  - [ ] Підключення по UART (`SERIAL5`/`SERIAL6`, `SERIALx_PROTOCOL = 2`, MAVLink2), авто-reconnect, таймаут `HEARTBEAT`.
  - [ ] Читання `ATTITUDE`, `GLOBAL_POSITION_INT`, `VFR_HUD`, `GPS_RAW_INT`, `EKF_STATUS_REPORT`.
  - [ ] Відправка `SET_GPS_GLOBAL_ORIGIN` при холодному старті без GPS.
  - [ ] Відправка **`ODOMETRY`** ($\ge 4$ Гц): `frame_id=MAV_FRAME_BODY_FRD (12)` / `LOCAL_FRD (20)`, `pos_covariance` (індекси `0, 6, 11, 15, 18, 20`), `reset_counter` (`+1` при скиданні на маяку), `quality` (`1..100` або `-1` при Fallback).
  - [ ] Перемикання джерел EKF3 на льоту через `MAV_CMD_SET_EKF_SOURCE_SET (42007)`.
  - [ ] Разове скидання позиції над маяком через `COMMAND_INT` (`MAV_FRAME_GLOBAL`, `param3=sigma_m`, `z=NaN`).
- [ ] **`src/uahybrid/runtime/replay.py`:** детермінований реплей `.bin` логів ArduPilot та JSONL-треків.
- [ ] **`src/uahybrid/runtime/loop.py`:** головний цикл з режимами `--mode shadow | advisory | replay` + `systemd`-сервіс для автозапуску на `Radxa Zero 3W`.

---

## 3. Фаза M3 — Легка VO та маяки під Radxa Zero 3W 2GB (`src/uahybrid/vision/`)
- [ ] **`src/uahybrid/vision/vo.py`** (ціль: `<200 МБ RAM`, `15–30 FPS` на 1 ядрі Cortex-A55):
  - [ ] `opencv-python-headless`, вхід `320×240 grayscale` зі швидким деінтерлейсом CVBS.
  - [ ] Оптичний потік (`goodFeaturesToTrack` + `calcOpticalFlowPyrLK`).
  - [ ] Метрика якості картинки (кількість треків + дисперсія контрасту) для автоперемикання **VO ↔ Fallback**.
- [ ] **`src/uahybrid/vision/calib.py`:** калібрування `Caddx Ratel Pro` (шахівниця).
- [ ] **`src/uahybrid/vision/matcher.py`:** зіставлення кадр ↔ патч маяка (`ORB`/`AKAZE`), запускається **тільки в зоні пошуку маяка** (`dist < r_err + capture_m`).
- [ ] **`src/uahybrid/vision/fixes.py`:** генерація `Fix(sigma_xy, "landmark")` з гейтингом через `drift3d.py` (захист від хибного збігу/спуфінгу).

---

## 4. Фаза M4 — Залізо, ArduPlane 4.5.7 та калібровка дрейфу
- [ ] Встановити `Matek ASPD-4525`, перевірити `ARSPD_TYPE`, винести/відкалібрувати компас `HGLRC M100-5883`.
- [ ] Живлення `Radxa Zero 3W`: окремий BEC `5 В / 3 А` ≥8S або шина `Vx` (8 А); **не** 5 В BEC польотника на 2 А.
- [ ] Налаштування ArduPlane 4.5.7:
  - [ ] `AHRS_OPTIONS`: заборона неконтрольованого відкату з `EKF3` у `DCM` під час РЕБ.
  - [ ] `ahrs-set-origin.lua` на SD-карті FC (резервний холодний старт без GPS).
  - [ ] `VISO_TYPE = 3`, `VISO_POS_X/Y/Z`, `EK3_SRC1_POSXY = 6`, `EK3_SRC1_POSZ = 1` (Baro).
- [ ] **Політ 1 (з GNSS):** записати `.bin` (із airspeed) + DVR-відео (різкий кивок крилом для синхронізації).
- [ ] `experiments/exp_real_drift.py`: віртуальні відключення GNSS → реальні $\sigma_{\text{heading}}, \sigma_{\text{scale}}, \sigma_{\text{wind}}$ → оновити `configs/default.yaml`.

---

## 5. Фаза M5 — Повне тестування

### 5.1. Unit-тести (`pytest`)
- [x] 16 існуючих файлів у `tests/` залишаються зеленими (`test_astar`, `test_bench_board`, `test_config`, `test_drift3d`, `test_geo`, `test_inflate`, `test_maps`, `test_shield`, `test_sim`, `test_smooth`, `test_terrain`, `test_ua3d`, `test_ua_astar`, `test_ua_rs`, `test_wind`, `test_world`).
- [ ] `test_integrity_rules.py` — L0 правила (спуфінг, глушіння, забитий Піто).
- [ ] `test_integrity_stats.py` — CUSUM / $\chi^2$ (різкий стрибок, повільний відтяг, нормальний вітер).
- [ ] `test_wind_est.py` — оцінка й заморожування вітру.
- [ ] `test_dem.py` — читання DEM, інтерполяція, межі карти.
- [ ] `test_replay.py` — детермінований реплей.
- [ ] `test_mav_in.py` — mock `pymavlink`, `ODOMETRY`, `reset_counter`, `MAV_CMD_SET_EKF_SOURCE_SET`, reconnect.
- [ ] `test_loop.py` — режими `shadow` / `advisory` / `replay`.
- [ ] `test_vo.py` — оптичний потік, перемикання VO ↔ Fallback на чорному/однорідному кадрі.
- [ ] `test_vision_fixes.py` — валідація/відхилення хибного маяка за `r_err`.

### 5.2. Офлайн-прогін на DVR-відео
- [ ] Прогін `vo.py` + `matcher.py` на відео (день, сутінки, однорідна поверхня/вода, тряска).
- [ ] Зафіксувати: FPS, p95 затримку, RAM (ціль: **<600 МБ** на Radxa 2GB), % успішних фіксів на маяках.

### 5.3. SITL (WSL2, ArduPlane 4.5.7)
- [ ] Повний маршрут із `SIM_GPS_DISABLE = 1` + перехід `EK3_SRC1` + боковий вітер.
- [ ] Перевірити реакцію на обрив відео (Fallback) та обрив MAVLink (Watchdog).

### 5.4. Стендовий тест (`Radxa Zero 3W 2GB`, без пропелерів)
- [ ] `free -h` на Debian CLI без GUI (без своп-шторму).
- [ ] `python tools/bench_board.py --soak` → вердикт **GREEN**.
- [ ] 30 хв під навантаженням: температура CPU, просідання живлення, відсутність наводок на `C/N0` GNSS.

### 5.5. Польоти (з дозволами та ручним перехопленням)
- [ ] **M7 (ADVISORY):** 2–3 польоти з GNSS — без хибних тривог `integrity`.
- [ ] **M8 (CONTROLLED):** подача `ODOMETRY` / скидання на маяку в реальному польоті на коротких відрізках.

---

## 6. Документація, МАН і реліз `v1.0.0`
- [ ] Оновити `README.md`: чесно вказати статус `rust/ua_core` (`planned/optional`), додати секцію про **3D-ядро, VO, Fallback та Radxa Zero 3W**.
- [ ] Зібрати CSV/графіки для МАН у `results/` (`pareto.png`, `bench_ua3d.md`, `real_drift.md`).
- [ ] `ruff check src tests experiments tools`, `mypy src`, `pytest -v` — 0 помилок.
- [ ] Зелений CI на GitHub Actions і тег `v1.0.0`.

## Definition of Done
1. Усі нові модулі (`integrity/`, `dem.py`, `runtime/`, `vision/`) написані та покриті тестами.
2. `ruff`, `mypy`, `pytest` — 100% зелені локально й у GitHub Actions.
3. Пройдено `ua3d` бенчмарк `200×200` і `bench_board.py --soak` (GREEN).
4. `README.md` відповідає реальній кодовій базі, є результати для МАН і реліз `v1.0.0`.