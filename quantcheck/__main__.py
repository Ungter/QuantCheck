"""python -m quantcheck: exit code 0 pass, 1 thresholds failed, 2 usage/validation error."""
import sys

from .cli import main

if __name__ == '__main__':
    sys.exit(main())
