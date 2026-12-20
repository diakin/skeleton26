#!/usr/bin/env python3
"""
skeleton26, этап 4: сборка страницы просмотра в один файл.

Использование:
    python3 tools/build_web.py

Собирает web/src/main.js с Three.js (esbuild из web/node_modules, `npm install` в web/) в
один скрипт и кладёт его вместе с data/skeleton.json, meshes/skeleton.bin, data/soft.json и
meshes/soft.bin, meshes/z-anatomy/structures.json и soft.bin (base64) в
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
    payload = {'skeleton': skeleton, 'mesh': base64.b64encode(mesh).decode('ascii')}
    softPath = os.path.join(REPO, 'data', 'soft.json')
    if os.path.exists(softPath):		# этап 8: хрящи, связки, мышцы
        soft = json.load(open(softPath))
        for structure in soft['structures']:
            source = structure.pop('source', None) or ['']
            if source[0].startswith('3.0:'):	# сетка из BodyParts3D 3.0, перенесённая на скелет 4.0
                structure['release'] = '3.0'
            elif source[0].startswith('HRA:'):	# сетка из Human Reference Atlas
                structure['release'] = 'hra'
        payload['soft'] = soft
        payload['softMesh'] = base64.b64encode(open(os.path.join(REPO, soft['meshFile']), 'rb').read()).decode('ascii')
    zaPath = os.path.join(REPO, 'meshes', 'z-anatomy', 'structures.json')
    if os.path.exists(zaPath):		# этап 9: слой Z-Anatomy (CC BY-SA 4.0)
        za = json.load(open(zaPath))
        za.pop('skipped', None)
        for structure in za['structures']:
            structure.pop('source', None)
            structure.pop('license', None)
        payload['za'] = za
        payload['zaMesh'] = base64.b64encode(open(os.path.join(REPO, za['meshFile']), 'rb').read()).decode('ascii')
    data = 'window.SKELETON26_DATA=' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';'
    template = open(os.path.join(WEB, 'index.html'), encoding='utf-8').read()
    script = open(bundle, encoding='utf-8').read()
    if '</script' in script or '</script' in data:
        sys.exit('script contains </script>')
    note = ''
    if 'za' in payload:
        note = ('  Слой мягких тканей Z-Anatomy (структуры с пометкой «Z»): Z-Anatomy — The libre 3D atlas of anatomy,\n'
                '  CC BY-SA 4.0 (https://github.com/Z-Anatomy/The-blend, https://creativecommons.org/licenses/by-sa/4.0/);\n'
                '  эти сетки перенесены, упрощены и привязаны к костям в skeleton26 и распространяются под CC BY-SA 4.0.\n')
    page = template.replace('/*ZA_NOTE*/\n', note).replace('/*DATA*/', data).replace('/*BUNDLE*/', script)
    output = os.path.join(WEB, 'dist', 'skeleton26.html')
    with open(output, 'w', encoding='utf-8') as target:
        target.write(page)
    os.remove(bundle)
    print(f'{output}: {len(page.encode("utf-8")) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
