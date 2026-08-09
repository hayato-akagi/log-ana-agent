from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


def build_demo_zip(out_path: Path) -> Path:
    """Synthesize a small multi-component, multi-format zip for manual/automated
    testing without needing real device logs."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr(
            "logs/network.log",
            "\n".join(
                [
                    "2026-01-01 10:00:00 [INFO] [network] link up",
                    "2026-01-01 10:00:05 [WARN] [network] packet delay rising",
                    "2026-01-01 10:00:07 [ERROR] [network] connection timeout to gateway",
                ]
            )
            + "\n",
        )
        zf.writestr(
            "logs/sensor/sensor.log",
            "\n".join(
                [
                    "2026-01-01 10:00:00 [INFO] [sensor] reading nominal",
                    "2026-01-01 10:00:09 [ERROR] [sensor] read failure after upstream timeout",
                ]
            )
            + "\n",
        )
        zf.writestr(
            "logs/agent_events.json",
            "\n".join(
                [
                    '{"timestamp":"2026-01-01T10:00:00Z","component":"agent","level":"INFO","message":"session start"}',
                    '{"timestamp":"2026-01-01T10:00:10Z","component":"agent","level":"ERROR","message":"sensor read failure detected"}',
                ]
            )
            + "\n",
        )
        zf.writestr(
            "logs/gateway_notes.txt",
            "\n".join(
                [
                    "Field technician notes for the gateway unit.",
                    "Saw intermittent slowdowns this morning before the outage.",
                    "Rebooted the unit once around 10am, did not fully resolve it.",
                ]
            )
            + "\n",
        )

    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic demo zip for manual CLI testing")
    parser.add_argument("--out", default="app/samples/demo.zip")
    args = parser.parse_args(argv)

    out_path = build_demo_zip(Path(args.out))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
