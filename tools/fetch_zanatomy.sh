#!/bin/sh
# skeleton26: скачать Z-Anatomy (CC BY-SA 4.0) в каталог $1 (по умолчанию ./z-anatomy) и
# распаковать Startup.blend. Источник: https://github.com/Z-Anatomy/The-blend
set -e
target=${1:-z-anatomy}
mkdir -p "$target"
if [ ! -d "$target/the-blend" ]; then
    git clone --depth 1 https://github.com/Z-Anatomy/The-blend "$target/the-blend"
fi
unzip -qo "$target/the-blend/Z-Anatomy.zip" -d "$target/unz"
echo "Startup.blend: $target/unz/Z-Anatomy/Startup.blend"
echo "TA2.csv:       $target/the-blend/TA2.csv"
