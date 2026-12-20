# Авторство данных / Attribution

## BodyParts3D

Сетки костей в `meshes/` и всё, что из них получено (упрощённые сетки, файлы `.glb`), —
производные базы BodyParts3D.

> BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International.

- Лицензия: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html
  (CC BY 4.0, страница обновлена 27.02.2025; в комментариях старых файлов OBJ упоминается
  прежняя лицензия CC BY-SA 2.1 Japan — действует текущая, указанная на официальной странице)
- Загрузка: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html
- Исходный архив: `isa_BP3D_4.0_obj_99.zip` (BodyParts3D 4.0), списки частей
  `isa_parts_list_e.txt`, `isa_element_parts.txt` и связанные.
- Мышцы и хрящи, которых нет в 4.0 (широчайшая мышца спины, мышцы брюшной стенки, жевательные,
  мимические и др.): `BodyParts3D_3.0_obj_99.zip` и `parts_list_e.txt` выпуска 3.0
  (https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/; лицензия CC BY 4.0 — README_e.html
  этого выпуска, раздел 3.1). Сетки перенесены на скелет 4.0 (`tools/bp3d30_align.py`), у них в
  `data/soft.json` поле `source` начинается с `3.0:`.

## Human Reference Atlas

Мениски коленного сустава (4 структуры в `data/soft.json` и `meshes/soft.bin`, поле `source`
начинается с `HRA:`) — производные эталонного органа «knee» (мужское левое и правое колено, v1.2)
библиотеки эталонных объектов 3D Human Reference Atlas, построенного по Visible Human Male
(National Library of Medicine).

> HuBMAP CCF 3D Reference Object Library, Human Reference Atlas (https://humanatlas.io/3d-reference-library), licensed under CC BY 4.0.

- Лицензия: CC BY 4.0, https://hubmapconsortium.github.io/ccf/pages/ccf-3d-reference-library.html
  (раздел License).
- Файлы: https://cdn.humanatlas.io/digital-objects/ref-organ/knee-male-left/v1.2/assets/3d-vh-m-knee-l.glb,
  https://cdn.humanatlas.io/digital-objects/ref-organ/knee-male-right/v1.2/assets/3d-vh-m-knee-r.glb
- Изменения в проекте: из файла взят только мениск; он перенесён на кости BodyParts3D
  (`tools/hra_knee.py`), разделён на медиальный и латеральный, вершины, попавшие внутрь
  большеберцовой кости, вынесены на её поверхность, сетка упрощена и привязана к большеберцовой кости.
- Изменения в проекте: выбраны кости, части одной кости сведены вместе, сетки упрощены и
  переведены в оси сегментов скелета.

Тот, кто использует сетки из этого репозитория, должен сохранять строку авторства выше.

## Z-Anatomy (слой мягких тканей, ветка `z-anatomy`)

Каталог `meshes/z-anatomy/` (сетки мышц, связок, хрящей и их описание с латинскими названиями) —
производные Z-Anatomy, распространяются по CC BY-SA 4.0.

> Z-Anatomy — The libre 3D atlas of anatomy, CC BY-SA 4.0.
> Модели Z-Anatomy основаны на BodyParts3D, © The Database Center for Life Science.

- Лицензия: https://creativecommons.org/licenses/by-sa/4.0/ (текст — `meshes/z-anatomy/LICENSE`)
- Источник: https://github.com/Z-Anatomy/The-blend (`Z-Anatomy.zip` → `Startup.blend`; `TA2.csv` — латынь)
- Изменения в проекте: применены модификаторы Subdivision и Solidify, сетки перенесены в систему
  координат skeleton26 по костям, упрощены, привязаны к костям; убраны структуры, уже имеющиеся
  в слое BodyParts3D; исправлена латынь капсул суставов и менисково-большеберцовых связок.
  Подробно — `meshes/z-anatomy/README.md` и `docs/STAGE9.md`.

При распространении сеток этого каталога и сделанного из них нужно сохранять строку авторства
выше и выпускать переработку под CC BY-SA 4.0.

## Справочные источники чисел

Пределы движений, центры и оси суставов в `data/` вычислены в проекте или взяты как числа из
справочников и статей; сетки и тексты этих источников в репозиторий не входят. Источники
перечислены в `docs/PLAN.md` и будут указаны у каждой таблицы в `data/`.
