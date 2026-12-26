"""`python -m noxa` équivaut à la commande `noxa`."""

import sys

from .cli import main

sys.exit(main())
