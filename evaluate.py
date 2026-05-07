"""根目录入口:薄 wrapper,实际逻辑在 src/evaluate.py"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.evaluate import main

if __name__ == "__main__":
    main()
