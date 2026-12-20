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
- Недостающие мышцы, связки и диски: проверены другие открытые источники,
  [docs/SOURCES.md](docs/SOURCES.md). Z-Anatomy (CC BY-SA 4.0) закрывает почти все пропуски; перенос не начат.
- Минимальная кинематическая схема человекообразного двуногого робота по данным скелета —
  18 степеней свободы, размеры и пределы из skeleton26, URDF: [docs/ROBOT_MINIMAL.md](docs/ROBOT_MINIMAL.md).
- Динамика этой схемы: человеческие массы и инерция звеньев, требования к приводам для бега 100 м
  за 12 с, прыжков и лестницы, силы мышц ноги, плеча и локтя на местах крепления (у руки — с огибанием головки плечевой кости и блока локтя): [docs/ROBOT_DYNAMICS.md](docs/ROBOT_DYNAMICS.md).

![мышцы](docs/viewer_muscles.png)

**Открыть:** скачать [web/dist/skeleton26.html](web/dist/skeleton26.html) и открыть двойным
щелчком — без сервера и без интернета.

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
| собранная страница `web/dist/skeleton26.html` | наш код (CC0 / MIT) + Three.js (MIT, © three.js authors) + данные и сетки (см. ниже) |
| свои данные (`data/`): таблицы костей, суставов, пределов, позы | CC0 1.0, [data/LICENSE](data/LICENSE) |
| сетки (`meshes/`) — производные BodyParts3D и, для менисков, Human Reference Atlas | CC BY 4.0, [meshes/LICENSE](meshes/LICENSE), авторство — [ATTRIBUTION.md](ATTRIBUTION.md) |

Не используются (иначе пришлось бы менять лицензию проекта): сетки и тексты Z-Anatomy и
Open3DModel (CC BY-SA), сетки OpenSim и MyoSuite, некоммерческие модели SKEL и SMS-Human.

## Каталоги

- `docs/` — план и описание работы
- `tools/` — программы подготовки данных (Python)
- `data/` — таблицы костей, суставов, пределов
- `meshes/` — сетки костей
- `web/` — страница просмотра
