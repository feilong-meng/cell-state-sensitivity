#!/usr/bin/env python3
"""Reproduce Figures 2–4, S1 and the fixed analytic Figure S2."""
from pathlib import Path
import subprocess
import sys


def main():
    directory = Path(__file__).resolve().parent
    for name in ('plot_figure2.py', 'plot_figure3.py', 'plot_figure4.py',
                 'plot_figure_s1.py', 'plot_figure_s2.py'):
        subprocess.run([sys.executable, str(directory / name)], check=True)


if __name__ == '__main__':
    main()
