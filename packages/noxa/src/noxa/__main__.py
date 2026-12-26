"""`python -m backtest_lib` équivaut à la commande `backtest`."""

import sys

from .cli import main

sys.exit(main())
