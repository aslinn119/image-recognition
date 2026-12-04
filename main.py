"""从仓库直接运行的入口，不要求预先安装项目。"""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from image_retrieval.cli import main

    raise SystemExit(main())
