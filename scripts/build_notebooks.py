"""Build notebooks/*.ipynb from the cell sources in notebooks/src/*.py.

Cells are separated by lines '# %%' (code) or '# %% [markdown]' (markdown; the
following comment lines '# ...' become the markdown text).
Usage: python scripts/build_notebooks.py
"""
import glob
import os

import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(src):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = '\n'.join(buf).strip('\n')
        if kind == 'markdown':
            text = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in open(src).read().splitlines():
        if line.startswith('# %%'):
            flush()
            kind, buf = ('markdown' if '[markdown]' in line else 'code'), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    out = os.path.join(ROOT, 'notebooks', os.path.basename(src)[:-3] + '.ipynb')
    nbformat.write(nb, out)
    print(out)


if __name__ == '__main__':
    for f in sorted(glob.glob(os.path.join(ROOT, 'notebooks', 'src', '*.py'))):
        build(f)
