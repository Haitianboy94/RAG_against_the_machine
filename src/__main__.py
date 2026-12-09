import fire
from .cli import RAGCLI
import sys


def main() -> None:
    try:
        fire.Fire(RAGCLI)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
