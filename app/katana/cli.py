"""Command line interface: ``python KATANA_computational_tool.py [config.txt]``."""

from __future__ import annotations

import argparse
import os
import sys
import warnings

from . import __version__
from .config import ConfigError, load_config, write_default_config


def build_parser():
    p = argparse.ArgumentParser(
        prog="KATANA_computational_tool",
        description="KATANA water activation loop model (JSI TRIGA). Reads a config file and writes results.",
    )
    p.add_argument("config", nargs="?", default="config.txt", help="configuration file (default: config.txt)")
    p.add_argument("-o", "--output-dir", help="override 'output_dir' from the config")
    p.add_argument("--show", action="store_true", help="open the plot windows at the end")
    p.add_argument("--no-plots", action="store_true", help="write tables only (fast)")
    p.add_argument("--init", action="store_true", help="write a documented default config file and exit")
    p.add_argument("--check", action="store_true", help="validate the config and input files, then exit")
    p.add_argument("-q", "--quiet", action="store_true", help="print errors only")
    p.add_argument("--version", action="version", version=f"KATANA computational tool {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = (lambda *a, **k: None) if args.quiet else print

    if args.init or not os.path.exists(args.config):
        if os.path.exists(args.config):
            print(f"'{args.config}' already exists; not overwritten.")
            return 1
        write_default_config(args.config)
        print(f"Default config file '{args.config}' has been created. Edit it and run again.")
        return 0

    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        try:
            cfg = load_config(args.config)
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 1
    pre = [str(w.message) for w in wlist]
    for w in pre:
        print(f"Warning: {w}", file=sys.stderr)

    if args.output_dir:
        cfg["output_dir"] = os.path.abspath(args.output_dir)
    if args.show:
        cfg["show_plots"] = True
    if args.check:
        from .config import describe

        print(describe(cfg))
        print("Configuration OK.")
        return 0

    from .run import run

    try:
        run(cfg, log=log, make_plots=False if args.no_plots else None, pre_warnings=pre)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
