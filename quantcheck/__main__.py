"""python -m quantcheck: exit code 0 pass, 1 thresholds failed, 2 usage/validation error."""
import sys

if __name__ == '__main__':
    if sys.argv[1:] == ['tui']:
        from .deps import bootstrap_tui
        if not bootstrap_tui():
            sys.exit(2)
    from .cli import main
    sys.exit(main())
