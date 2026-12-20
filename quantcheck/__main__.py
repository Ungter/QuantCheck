"""python -m quantcheck: exit code 0 pass, 1 thresholds failed, 2 usage/validation error."""
import sys

def main(argv=None):
    """Console script entry: first-run TUI bootstrap, then the CLI (returns the exit code)."""
    if argv is None and sys.argv[1:] == ['tui']:
        from .deps import bootstrap_tui
        if not bootstrap_tui():
            return 2
    from .cli import main as cli_main
    return cli_main(argv)


if __name__ == '__main__':
    sys.exit(main())
