#!/usr/bin/env python3
"""Reproduce numerical figures and the fixed analytic Figure S2; preserve Figure 1."""
from pathlib import Path
import subprocess
import sys


def main():
    directory = Path(__file__).resolve().parent
    for name in ('plot_figure2.py', 'plot_figure3.py', 'plot_figure4.py',
                 'plot_figure_s1.py', 'plot_figure_s2.py'):
        subprocess.run([sys.executable, str(directory / name)], check=True)
    print('Figure 1 is supplied as the editable figures/Figure_1_study_overview.svg diagram.')


if __name__ == '__main__':
    main()
