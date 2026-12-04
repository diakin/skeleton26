#!/usr/bin/env python3
"""
skeleton26, этап 4: сборка страницы просмотра в один файл.

Использование:
    python3 tools/build_web.py

Собирает web/src/main.js с Three.js (esbuild из web/node_modules, `npm install` в web/) в
один скрипт и кладёт его вместе с data/skeleton.json и meshes/skeleton.bin (base64) в
web/dist/skeleton26.html. Файл открывается двойным щелчком, без сервера и без интернета.
"""
import base64
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
WEB = os.path.join(REPO, 'web')


def main():
    bundle = os.path.join(WEB, 'dist', 'bundle.js')
    os.makedirs(os.path.dirname(bundle), exist_ok=True)
    esbuild = os.path.join(WEB, 'node_modules', '.bin', 'esbuild')
    subprocess.run([esbuild, os.path.join(WEB, 'src', 'main.js'), '--bundle', '--format=iife', '--minify',
                    '--target=chrome109', '--legal-comments=none', f'--outfile={bundle}'], check=True)
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    mesh = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    data = 'window.SKELETON26_DATA=' + json.dumps(
        {'skeleton': skeleton, 'mesh': base64.b64encode(mesh).decode('ascii')},
        ensure_ascii=False, separators=(',', ':')) + ';'
    template = open(os.path.join(WEB, 'index.html'), encoding='utf-8').read()
    script = open(bundle, encoding='utf-8').read()
    if '</script' in script or '</script' in data:
        sys.exit('script contains </script>')
    page = template.replace('/*DATA*/', data).replace('/*BUNDLE*/', script)
    output = os.path.join(WEB, 'dist', 'skeleton26.html')
    with open(output, 'w', encoding='utf-8') as target:
        target.write(page)
    os.remove(bundle)
    print(f'{output}: {len(page.encode("utf-8")) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
