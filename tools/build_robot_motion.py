#!/usr/bin/env python3
"""Сборка страницы движений робота в один файл: web/robot/motion.js + Three.js (esbuild из web/node_modules)
и data/robot_motion.json -> web/dist/robot_motion.html. Открывается двойным щелчком, без сервера и интернета.

Использование: python3 tools/robot_motion.py && python3 tools/build_robot_motion.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
WEB = os.path.join(REPO, 'web')


def main():
    bundle = os.path.join(WEB, 'dist', 'robot_motion.bundle.js')
    esbuild = os.path.join(WEB, 'node_modules', '.bin', 'esbuild')
    subprocess.run([esbuild, os.path.join(WEB, 'robot', 'motion.js'), '--bundle', '--format=iife', '--minify',
                    '--target=chrome109', '--legal-comments=none', f'--outfile={bundle}'], check=True)
    data = open(os.path.join(REPO, 'data', 'robot_motion.json'), encoding='utf-8').read()
    script = open(bundle, encoding='utf-8').read()
    os.remove(bundle)
    if '</script' in script or '</script' in data:
        sys.exit('script contains </script>')
    template = open(os.path.join(WEB, 'robot', 'index.html'), encoding='utf-8').read()
    page = template.replace('/*DATA*/', 'window.ROBOT_MOTION=' + data + ';').replace('/*BUNDLE*/', script)
    target = os.path.join(WEB, 'dist', 'robot_motion.html')
    with open(target, 'w', encoding='utf-8') as output:
        output.write(page)
    print(target, round(len(page.encode('utf-8')) / 1024), 'KB')


if __name__ == '__main__':
    main()
