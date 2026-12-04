import sys

from src.main import main

if __name__ == "__main__":
    main(["--family", "heatmap", *sys.argv[1:]])