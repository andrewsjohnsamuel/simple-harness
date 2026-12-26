"""Compatibility entry point; the maintained CLI lives in src/simple_harness."""

from simple_harness import main


if __name__ == "__main__":
    raise SystemExit(main())
