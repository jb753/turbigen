"""``python -m turbigen``, the same as the `turbigen` command."""

import sys

from turbigen._cli.main import main

sys.exit(main())
