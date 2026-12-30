"""
`serve` CLI command — starts the local FastAPI REST API server via uvicorn.
"""
from __future__ import annotations

import os
from argparse import Namespace


def serve(args: Namespace) -> None:
    try:
        import uvicorn
    except ImportError:
        print(
            "\nuvicorn is not installed.  Install it with:\n\n"
            "    pip install uvicorn\n"
        )
        return

    if args.host not in ("127.0.0.1", "localhost"):
        # 0.0.0.0 and :: listen on every address, and the host check can not read IPv6 addresses.
        any_name = args.host == "0.0.0.0" or ":" in args.host
        os.environ["ATTENTION_ALLOWED_HOST"] = "*" if any_name else args.host.lower()
        if args.host != "::1":
            print(
                f"\nWARNING: with --host {args.host}, everybody on your network can read and delete your sessions.\n"
                "There is no password. Leave out --host to keep the server on this computer only."
            )

    print(
        f"\nStarting attention-drift-detector API server at "
        f"http://{args.host}:{args.port}\n"
        f"  Docs: http://{args.host}:{args.port}/docs\n"
        f"  Press Ctrl+C to stop.\n"
    )

    uvicorn.run(
        "attention_drift_detector.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
