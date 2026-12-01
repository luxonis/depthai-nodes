import argparse
import json
import os
import sys

import pytest
from hubai_sdk import HubAIClient
from hubai_sdk.utils.types import ModelType
from zoo import get_models_by_platform

from depthai_nodes.logging import get_logger

logger = get_logger(__name__)


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "-nn",
        "--nn_archive_path",
        nargs="+",
        type=str,
        default="",
        help="Path(s) to the NNArchive.",
    )
    arg_parser.add_argument(
        "-m",
        "--model",
        type=str,
        nargs="+",
        default="",
        help="Model from HubAI.",
    )
    arg_parser.add_argument("-all", "--all", action="store_true", help="Run all tests")
    arg_parser.add_argument(
        "-p", "--parser", default="", help="Name of the specific parser to test."
    )
    arg_parser.add_argument(
        "--platform",
        type=str.lower,
        default="",
        choices=["", "both", "rvc2", "rvc4", "rvc2-usb", "rvc4-usb"],
        help="RVC platform to run the tests on. Default is both.",
    )
    arg_parser.add_argument(
        "-v",
        "--depthai-nodes-version",
        default="main",
        help="Branch or release of depthai-nodes. It is used when selecting the models to be tested. Default is main - means main branch and selects all available models. If release tag is provided it will look only for specific set of models.",
    )

    args = arg_parser.parse_args()
    if args.parser and (args.model or args.nn_archive_path):
        arg_parser.error(
            "-p cannot be combined with -m or -nn; it filters Zoo discovery"
        )
    nn_archive_path = args.nn_archive_path  # it is a list of paths
    model = args.model
    run_all = args.all
    parser = args.parser
    rvc_platform = "both" if args.platform == "" else args.platform

    if rvc_platform.endswith("-usb"):
        rvc_platform = rvc_platform.removesuffix("-usb")
        os.environ["DEPTHAI_PROTOCOL"] = "usb"

    supported_models = json.load(
        open(os.path.join(os.path.dirname(__file__), "supported_models.json"))
    )
    release_models = supported_models.get(args.depthai_nodes_version)
    if run_all and (nn_archive_path or model):
        raise ValueError("You can't pass both -all and -nn_archive_path or -model")
    run_all = not (model or nn_archive_path)

    logger.info(f"\nRun all tests: {run_all}")
    logger.info(f"RVC2 IP: {os.getenv('RVC2_IP', '')}")
    logger.info(f"RVC4 IP: {os.getenv('RVC4_IP', '')}")
    logger.info(
        f"RVC platform: {'RVC2 & RVC4' if rvc_platform == 'both' else rvc_platform}"
    )

    if run_all:
        platforms = (
            ["RVC2", "RVC4"] if rvc_platform == "both" else [rvc_platform.upper()]
        )
        model = get_models_by_platform(
            HubAIClient(api_key=os.environ["HUBAI_API_KEY"]),
            [ModelType[platform] for platform in platforms],
            team=os.environ["HUBAI_TEAM_SLUG"],
            parser=parser,
            release_models=release_models,
        )

    if not nn_archive_path and not model:
        raise ValueError("You have to pass either path to NNArchive or model")

    command = [
        "test_e2e.py",
        "test_native_parsing_neural_network.py",
        f"--nn_archive_path={nn_archive_path}",
        f"--platform={rvc_platform}",
        "-v",
        "--tb=short",
        "-r a",
        "--log-cli-level=DEBUG",
        "--color=yes",
        "-s",
    ]

    if model:
        command = [
            "test_e2e.py",
            "test_native_parsing_neural_network.py",
            f"--model={model}",
            f"--platform={rvc_platform}",
            "-v",
            "--tb=short",
            "-r a",
            "--log-cli-level=DEBUG",
            "--color=yes",
            "-s",
        ]

    exit_code = pytest.main(command)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
