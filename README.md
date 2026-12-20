# skeleton26

Интерактивный скелет человека для обучения студентов: все кости взрослого человека (около 206)
и мышцы, хрящи и связки, какие есть в BodyParts3D,
каждую можно выбрать и прочитать её латинское название, суставы двигаются только в своих
пределах, кисть и стопа — до последней кости запястья и предплюсны. Работает в браузере
(Three.js), без установки.

Interactive human skeleton for anatomy students: every bone selectable and labelled in Latin,
joints move within their ranges, full detail of hand and foot. Runs in a browser (Three.js).

## Состояние

- Этап 0 (решения, лицензии) — сделан.
- Этап 1 (импорт костей BodyParts3D) — сделан: 203 кости, латинские названия, таблица
  [data/bones.csv](data/bones.csv), рисунок [docs/stage1_skeleton.png](docs/stage1_skeleton.png),
  отчёт [docs/STAGE1.md](docs/STAGE1.md).
- Этап 2 (сегменты, центры и оси суставов) — сделан: 206 костей, отчёт [docs/STAGE2.md](docs/STAGE2.md).
- Этап 3 (кинематика, пределы, связи) — сделан: 250 степеней свободы, 23 органа управления,
  [docs/STAGE3.md](docs/STAGE3.md).
- Этапы 4–7 (страница, позы и перетаскивание, пересечения, вывод в glTF/BVH/PNG) — сделаны,
  [docs/VIEWER.md](docs/VIEWER.md).
- Этап 8 (хрящи, связки, мышцы) — сделан: 456 мышц и их частей, 56 хрящей, дисков и менисков,
  22 связки, идут за позой, [docs/STAGE8.md](docs/STAGE8.md). Из них 78 структур, которых нет в
  BodyParts3D 4.0 (широчайшая мышца спины, мышцы живота, жевательные, мимические и др.), взяты из
  выпуска 3.0 той же базы и перенесены на скелет 4.0: [docs/BP3D30.md](docs/BP3D30.md). Мениски —
  из Human Reference Atlas (CC BY 4.0): [docs/HRA_KNEE.md](docs/HRA_KNEE.md).
- Этап 9 (ветка `z-anatomy`): недостающие мышцы, связки и хрящи из Z-Anatomy — 394 структуры
  (капсулы и связки суставов, мышцы, которых нет в BodyParts3D), отдельным
  слоем под CC BY-SA 4.0, [docs/STAGE9.md](docs/STAGE9.md); выбор источника — [docs/SOURCES.md](docs/SOURCES.md).
- Минимальная кинематическая схема человекообразного двуногого робота по данным скелета —
  18 степеней свободы, размеры и пределы из skeleton26, URDF: [docs/ROBOT_MINIMAL.md](docs/ROBOT_MINIMAL.md).
- Динамика этой схемы: человеческие массы и инерция звеньев, требования к приводам для бега 100 м
  за 12 с, прыжков и лестницы, силы мышц ноги, плеча и локтя на местах крепления (у руки — с огибанием головки плечевой кости и блока локтя): [docs/ROBOT_DYNAMICS.md](docs/ROBOT_DYNAMICS.md).
- Свободное движение (сальто, подтягивание, стойка на руках, удар по мячу, вращение, приземление):
  какие суставы добавить к схеме, моменты, скорости и мощности приводов, энергетика:
  [docs/ROBOT_MOTIONS.md](docs/ROBOT_MOTIONS.md).
- Анимация движений робота (ходьба, приседания, бег): приводы на местах мышц, моменты в суставах, реакция
  опоры — страница `web/dist/robot_motion.html`, описание [docs/ROBOT_WALK.md](docs/ROBOT_WALK.md) и
  [docs/ROBOT_SQUAT_RUN.md](docs/ROBOT_SQUAT_RUN.md).
- Проверка центра масс туловища в схемах робота (смещён вперёд на 3,4–4,3 см): [docs/TRUNK_COM.md](docs/TRUNK_COM.md).
- Расширенная схема — 33 степени свободы: корпус, шея, поворот плеча, пронация, кисть, хват, пальцы
  стопы; звенья de Leva, требования к приводам в URDF: [docs/ROBOT_EXTENDED.md](docs/ROBOT_EXTENDED.md).

![мышцы](docs/viewer_muscles.png)

**Открыть:** скачать [web/dist/skeleton26.html](web/dist/skeleton26.html) и открыть двойным
щелчком — без сервера и без интернета.
В клоне репозитория то же открывает [index.html](index.html) в корне — он нужен и как главный
файл проекта в unIDE (тип WebSite, папка — корень репозитория).

![skeleton26](docs/viewer_main.png)

План и этапы — [docs/PLAN.md](docs/PLAN.md).

## Решения (04.12.2026)

| Вопрос | Решение |
|---|---|
| Кости | BodyParts3D 4.0 (CC BY 4.0); недостающие в 4.0 мышцы — из BodyParts3D 3.0 (CC BY 4.0); мениски — Human Reference Atlas (CC BY 4.0) |
| Суставы, оси, пределы | вычисляются по костям, сверка с OpenSim (Rajagopal 2016, Bruno spine_ribcage) и MyoSuite (кисть) — только числа |
| Просмотр | страница в браузере, Three.js из репозитория (работает без интернета); Chrome 109 (Windows 7) и новый Chrome |
| Кисть и стопа | максимально подробно: каждая кость запястья и предплюсны — отдельное тело с малыми движениями, все фаланги, сесамовидные |
| Подписи | латынь (Terminologia Anatomica 2); английские названия FMA — вторым языком по переключателю |

## Лицензии

| Часть | Лицензия |
|---|---|
| код (`tools/`, `web/src/`) | CC0 1.0 (общественное достояние) или MIT — на выбор, [LICENSE](LICENSE) |
| собранная страница `web/dist/skeleton26.html` | наш код (CC0 / MIT) + Three.js (MIT, © three.js authors) + данные и сетки (см. ниже), в ветке `z-anatomy` — и слой Z-Anatomy (CC BY-SA 4.0) |
| свои данные (`data/`): таблицы костей, суставов, пределов, позы | CC0 1.0, [data/LICENSE](data/LICENSE) |
| сетки костей и слой мягких тканей BodyParts3D (`meshes/`; мениски — производные Human Reference Atlas) | CC BY 4.0, [meshes/LICENSE](meshes/LICENSE), авторство — [ATTRIBUTION.md](ATTRIBUTION.md) |
| слой мягких тканей Z-Anatomy (`meshes/z-anatomy/`, ветка `z-anatomy`) | CC BY-SA 4.0, [meshes/z-anatomy/LICENSE](meshes/z-anatomy/LICENSE), [README](meshes/z-anatomy/README.md) |

Сетки Z-Anatomy (CC BY-SA) лежат только в `meshes/z-anatomy/` и на лицензию остальных файлов не
влияют; собранная страница содержит этот слой, поэтому при её распространении слой Z-Anatomy
подчиняется CC BY-SA 4.0. Не используются: Open3DModel (исходники недоступны), сетки OpenSim и
MyoSuite, некоммерческие модели SKEL и SMS-Human и модели с ограничением NC.

## Каталоги

- `docs/` — план и описание работы
- `tools/` — программы подготовки данных (Python)
- `data/` — таблицы костей, суставов, пределов
- `meshes/` — сетки костей
- `web/` — страница просмотра
