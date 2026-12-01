import argparse
import time
from pathlib import Path

import depthai as dai
from utils import get_unsupported_reason


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a Zoo or local archive for an E2E test."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model")
    source.add_argument("--nn-archive", type=Path)
    parser.add_argument("--platform", required=True, choices=["RVC2", "RVC4"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--native-parsers", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    if args.model:
        print(
            f"Fetching model {args.model} for {args.platform} (uncached).", flush=True
        )
        model_desc = dai.NNModelDescription(model=args.model, platform=args.platform)
        archive_path = Path(
            dai.getModelFromZoo(model_desc, useCached=False, progressFormat="json")
        ).resolve()
        print(f"Model downloaded in {time.monotonic() - started:.1f}s.", flush=True)
    else:
        archive_path = args.nn_archive.resolve()
    print(f"Validating NN archive {archive_path}.", flush=True)
    archive = dai.NNArchive(archive_path)
    if args.platform not in {
        platform.name for platform in archive.getSupportedPlatforms()
    }:
        raise ValueError(
            f"NN archive does not support requested platform {args.platform}"
        )
    reason = get_unsupported_reason(archive, native_parsers=args.native_parsers)
    if reason:
        print(f"Excluding {args.model or archive_path}: {reason}", flush=True)
        args.output.write_text(reason, encoding="utf-8")
        raise SystemExit(8)
    args.output.write_text(str(archive_path), encoding="utf-8")
    print(f"Model prepared in {time.monotonic() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
