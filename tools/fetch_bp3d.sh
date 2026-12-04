#!/bin/sh
# skeleton26: скачать BodyParts3D 4.0 (CC BY 4.0) в каталог $1 (по умолчанию ./bp3d)
# и распаковать сетки. Источник: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html
set -e
target=${1:-bp3d}
base=https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST
mkdir -p "$target"
for name in isa_parts_list_e.txt partof_parts_list_e.txt isa_inclusion_relation_list.txt \
            partof_inclusion_relation_list.txt isa_element_parts.txt partof_element_parts.txt \
            isa_BP3D_4.0_obj_99.zip; do
    curl -fL -C - -o "$target/$name" "$base/$name"
done
unzip -qo "$target/isa_BP3D_4.0_obj_99.zip" -d "$target"
echo "BodyParts3D 4.0 in $target"
