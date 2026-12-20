# Источники мягких тканей сверх BodyParts3D

Проверка от 04.12.2026: какие открытые модели закрывают структуры, которых нет в BodyParts3D 4.0.

**20.12.2026:** большая часть пропущенных мышц есть в BodyParts3D 3.0 (той же базе, CC BY 4.0) — они
взяты оттуда и перенесены на скелет 4.0, [BP3D30.md](BP3D30.md). Там же — таблица того, чего ещё нет,
и лицензии других источников (Human Reference Atlas — колено, Andreassen 2023).

## Чего не хватает в BodyParts3D 4.0 (без дополнения из 3.0)

- Мышцы брюшной стенки: прямая, внутренняя косая, поперечная.
- Мышцы спины: широчайшая мышца спины, квадратная мышца поясницы, многораздельные.
- Мышцы головы: жевательная, височная, крыловидные, мимические (из мимических есть только platysma).
- Суставные хрящи, мениски, суставные капсулы, большинство связок суставов.
- Межпозвонковый диск T12–L1.

## Проверенные источники

| Источник | Лицензия | Доступ | Итог |
|---|---|---|---|
| Z-Anatomy, `github.com/Z-Anatomy/The-blend` | CC BY-SA 4.0 | файл Startup.blend (Blender 3.5, 307 МБ) в Z-Anatomy.zip | закрывает почти все пропуски, см. ниже |
| Open3DModel, anatomytool.org | CC BY-SA | страница с исходниками (node 63903) на 04.12.2026 открывается как припаркованный домен | не проверено |
| Newey, мышцы головы и шеи, anatomytool.org (node 60537) | CC BY-NC-SA | файла для скачивания нет, только просмотр; голова другого человека (скан кожи, череп по КТ), мышцы смоделированы заново | не подходит: нет файла, другая анатомия, ограничение NC |

## Z-Anatomy: что найдено

Объекты прочитаны программой `tools/blendinfo.py` прямо из .blend, без Blender. В файле 4569 сеток, 951 кривая и 1660 текстовых подписей. Правые и левые структуры используют одну сетку, отражённую преобразованием объекта. Суффиксы `.o*` / `.e*` обозначают отдельные сетки мест начала и прикрепления мышц.

Число вершин — у одной стороны.

| Структура | Объект Z-Anatomy | Вершин |
|---|---|---|
| m. rectus abdominis | Rectus abdominis muscle | 10304 |
| m. obliquus internus abdominis | Internal abdominal oblique muscle | 14411 |
| m. transversus abdominis | Transversus abdominis muscle | 17164 |
| m. pyramidalis | Pyramidalis muscle | есть |
| m. latissimus dorsi | Latissimus dorsi muscle | 10796 |
| m. quadratus lumborum | Quadratus lumborum muscle | 1416 |
| mm. multifidi | Multifidus colli / thoracis / lumborum muscle | 696 / 1987 / 1413 |
| m. masseter | Superficial / Deep part of masseter | 702 / 497 |
| m. temporalis | Temporalis muscle | 5126 |
| mm. pterygoidei | Medial pterygoid muscle, Superior / Inferior head of lateral pterygoid muscle | есть |
| мимические | Frontalis, Occipitalis, Temporoparietalis, Orbicularis oris, Orbital / Palpebral part of orbicularis oculi, Zygomaticus major / minor, Risorius, Levator labii superioris, Levator anguli oris, Levator nasolabialis, Depressor anguli oris, Depressor labii inferioris, Depressor septi nasi, Mentalis, Nasalis, Procerus, Corrugator supercilii | 85…2933 |
| подзатылочные | Rectus capitis posterior major / minor, Obliquus capitis superior / inferior, Rectus capitis anterior / lateralis | есть |
| межпозвонковые диски | Intervertebral disc C2-C3 … L5-S1, включая T12-L1 | 346…1795 |
| мениски | Medial meniscus, Lateral meniscus, meniscotibial ligaments | 36 / 60 — сетки грубые |
| губы и диски суставов | Acetabular labrum, Glenoid labrum, Articular disc ВНЧС, грудино-ключичного, акромиально-ключичного, дистального лучелоктевого суставов, Interpubic disc | есть |
| капсулы | плечевого, локтевого, лучезапястного, тазобедренного, коленного, ВНЧС, межфаланговых и др. | 175…461 |
| связки | около 180 объектов: крестообразные, коллатеральные, связки стопы и кисти, позвоночника, таза | есть |

**Не найдено:** суставные (гиалиновые) хрящи на суставных поверхностях. Щёчная мышца в Z-Anatomy
есть под названием «Bucinator» (написание TA); при первой проверке искалось «Buccinator».

Грубое сопоставление названий с тем, что уже есть в skeleton26: около 110 мышц или частей мышц, около 180 связок и капсул, около 55 хрящей, дисков и менисков, около 85 фасций, апоневрозов, сухожилий и сумок. Названия у двух проектов записаны по-разному, поэтому числа приблизительные.

## Лицензия

- Z-Anatomy выпускает свои модели под CC BY-SA 4.0. В атрибуции проекта BodyParts3D указан под CC BY-SA 2.1 Japan — это прежняя лицензия BodyParts3D; skeleton26 использует версию 4.0 под CC BY 4.0.
- Сетки, взятые из Z-Anatomy и переработанные (прореживание, перевод в метры, привязка к костям), могут распространяться только под CC BY-SA 4.0 или совместимой лицензией.
- Поэтому слой Z-Anatomy, если его добавлять, кладётся отдельной папкой со своим LICENSE (CC BY-SA 4.0). Кости, суставы и данные skeleton26 остаются CC0, сетки BodyParts3D — CC BY 4.0.
- Ограничения NC в этом слое нет: CC BY-SA разрешает и коммерческое использование, в том числе в платных курсах.

## Перенос

Сделан в ветке `z-anatomy`: 477 структур, отчёт — [STAGE9.md](STAGE9.md).

## Что нужно было для переноса

1. Прочитать из .blend вершины и грани нужных сеток и матрицы объектов (расширить `tools/blendinfo.py`).
2. Найти преобразование координат Z-Anatomy → skeleton26 по общим костям (обе модели происходят из BodyParts3D).
3. Исключить структуры, которые уже есть из BodyParts3D, чтобы не было двойных сеток.
4. Прорежить, привязать к костям тем же способом, что и в этапе 8, и выгрузить в `meshes/z-anatomy/` с отдельным LICENSE и ATTRIBUTION.
5. Во вьюере пометить структуры этого слоя источником и лицензией.
