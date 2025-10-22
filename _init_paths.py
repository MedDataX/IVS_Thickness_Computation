import sys
import os


def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

this_dir = os.path.dirname(__file__)
add_path(this_dir)

target_dir = os.path.join('./')
add_path(target_dir)


