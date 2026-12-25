"""CLI wrapper: explicit offline tuning, no activation or model downloads."""

import sys

from mlx_one.mlxboost.native.__main__ import main

if __name__ == "__main__":
    sys.argv.insert(1, "tune")
    main()
