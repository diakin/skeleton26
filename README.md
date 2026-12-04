# skeleton26

Интерактивный скелет человека для обучения студентов: все кости взрослого человека (около 206),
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
- Этап 2 (сегменты и центры суставов) — следующий.

План и этапы — [docs/PLAN.md](docs/PLAN.md).

## Решения (04.12.2026)

| Вопрос | Решение |
|---|---|
| Кости | BodyParts3D 4.0 (CC BY 4.0) |
| Суставы, оси, пределы | вычисляются по костям, сверка с OpenSim (Rajagopal 2016, Bruno spine_ribcage) и MyoSuite (кисть) — только числа |
| Просмотр | страница в браузере, Three.js из репозитория (работает без интернета); Chrome 109 (Windows 7) и новый Chrome |
| Кисть и стопа | максимально подробно: каждая кость запястья и предплюсны — отдельное тело с малыми движениями, все фаланги, сесамовидные |
| Подписи | латынь (Terminologia Anatomica 2); английские названия FMA — вторым языком по переключателю |

## Лицензии

| Часть | Лицензия |
|---|---|
| код (`tools/`, `web/`) | CC0 1.0 (общественное достояние) или MIT — на выбор, [LICENSE](LICENSE) |
| свои данные (`data/`): таблицы костей, суставов, пределов, позы | CC0 1.0, [data/LICENSE](data/LICENSE) |
| сетки костей (`meshes/`) — производные BodyParts3D | CC BY 4.0, [meshes/LICENSE](meshes/LICENSE), авторство — [ATTRIBUTION.md](ATTRIBUTION.md) |

Не используются (иначе пришлось бы менять лицензию проекта): сетки и тексты Z-Anatomy и
Open3DModel (CC BY-SA), сетки OpenSim и MyoSuite, некоммерческие модели SKEL и SMS-Human.

## Каталоги

- `docs/` — план и описание работы
- `tools/` — программы подготовки данных (Python)
- `data/` — таблицы костей, суставов, пределов
- `meshes/` — сетки костей
- `web/` — страница просмотра
