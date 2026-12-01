# -*- coding: utf-8 -*-
"""
user path config (ray dir etc) in internals.yaml.

DMM, March 2026
"""

import os

_REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_FILE = os.path.join(_REPO_ROOT, 'internals.yaml')


def _load() -> dict:
    """internals.yaml -> dict. hand-rolled "key: value" parser, no PyYAML dep"""

    if not os.path.exists(_CONFIG_FILE):
        return {}
    config = {}
    with open(_CONFIG_FILE, 'r') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if ':' in line:
                key, _, value = line.partition(':')
                config[key.strip()] = value.strip()
    return config


def _save(config: dict) -> None:
    """dict -> internals.yaml"""

    with open(_CONFIG_FILE, 'w') as fh:
        fh.write('# OMSI user path configuration -- auto-generated, do not commit\n')
        fh.write('# Delete this file to re-run path setup prompts.\n')
        for key, value in config.items():
            fh.write('{}: {}\n'.format(key, value))


def _pick_directory(prompt: str) -> str:
    """folder picker dialog. no tkinter / headless -> system temp dir"""

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)

        messagebox.showinfo(
            'OMSI -- first-time path setup',
            '{}\n\nClick OK, then choose a folder.'.format(prompt),
            parent=root,
        )

        chosen = filedialog.askdirectory(
            title=prompt.splitlines()[0],
            initialdir=os.path.expanduser('~'),
            parent=root,
            mustexist=False,
        )
        root.destroy()

        if chosen:
            return chosen

        print('[OMSI] No folder selected -- using system temp directory.')

    except Exception as exc:
        print('[OMSI] GUI unavailable ({}) -- using system temp directory.'.format(exc))

    import tempfile
    return tempfile.gettempdir()


def get_path(key: str, prompt: str) -> str:
    """config path for key (e.g. 'ray_dir'); dialog on first run"""

    config = _load()

    if config.get(key, '').strip():
        return config[key].strip()

    path = _pick_directory(prompt)
    os.makedirs(path, exist_ok=True)

    config[key] = path
    _save(config)
    print('[OMSI] {} = {}  (saved to internals.yaml)'.format(key, path))

    return path
