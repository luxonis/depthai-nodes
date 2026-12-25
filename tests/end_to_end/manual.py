import argparse
import threading
from datetime import timedelta

import depthai as dai
from utils import get_input_shape, get_num_inputs

from depthai_nodes.logging import get_logger
from depthai_nodes.node import HostParsingNeuralNetwork, ParsingNeuralNetwork

parser = argparse.ArgumentParser()
parser.add_argument(
    "-nn", "--nn_archive", type=str, default=None, help="Path to the NNArchive."
)
parser.add_argument("-m", "--model", type=str, default=None, help="Model from HubAI.")
parser.add_argument("-ip", type=str, default="", help="IP of the device")
parser.add_argument(
    "--native-parsers",
    action="store_true",
    help="Use native DepthAI parsers through ParsingNeuralNetwork.",
)
args = parser.parse_args()

logger = get_logger(__name__)

if args.model:
    if "xfeat" in args.model or "convnext:large-" in args.model:
        logger.warning("Model %s is not supported in this test.", args.model)
        exit(8)

if not (args.nn_archive or args.model):
    raise ValueError("You have to pass either path to NNArchive or model.")

try:
    device = dai.Device(dai.DeviceInfo(args.ip))
    logger.debug(f"(1) Connected to device with IP/mxid: {args.ip}")
except Exception as e:
    logger.warning(e)
    logger.warning("Can't connect to the device with IP/mxid: %s", args.ip)
    exit(6)

with dai.Pipeline(device) as pipeline:
    camera_node = pipeline.create(dai.node.Camera).build()
    logger.debug("(2) Camera node created.")
    if args.model:
        model_desc = dai.NNModelDescription(
            model=args.model,
            platform=device.getPlatform().name,
        )
        try:
            nn_archive_path = dai.getModelFromZoo(model_desc, useCached=False)
            logger.debug("(3) NN archive downloaded.")
        except Exception as e:
            logger.warning(e)
            logger.warning(
                f"Couldn't find model {args.model} for {device.getPlatform().name} in the ZOO"
            )
            device.close()
            exit(7)
    else:
        nn_archive_path = args.nn_archive

    try:
        nn_archive = dai.NNArchive(nn_archive_path)
        logger.debug("(4) NN archive loaded.")
    except Exception as e:
        logger.warning(e)
        logger.warning(f"Couldn't load NN archive {nn_archive_path}.")
        device.close()
        exit(9)

    model_platforms = [platform.name for platform in nn_archive.getSupportedPlatforms()]

    if device.getPlatform().name not in model_platforms:
        logger.warning(f"Model not supported on {device.getPlatform().name}.")
        device.close()
        exit(5)

    if get_num_inputs(nn_archive) > 1:
        logger.warning(
            "This model has more than one input. Currently, only models with one input are supported."
        )
        device.close()
        exit(8)

    parser_names = {head.parser for head in nn_archive.getConfig().model.heads}
    if not args.native_parsers and "SSD" in parser_names:
        logger.warning(
            "SSD has no parser implementation in depthai-nodes and is not supported "
            "by this host-parser test."
        )
        device.close()
        exit(8)

    try:
        input_size = get_input_shape(nn_archive)
    except Exception as e:
        logger.warning(e)
        device.close()
        exit(8)

    image_type = (
        dai.ImgFrame.Type.BGR888i
        if device.getPlatform().name == "RVC4"
        else dai.ImgFrame.Type.BGR888p
    )
    manip = None

    if input_size[0] % 2 != 0 or input_size[1] % 2 != 0:
        manip = pipeline.create(dai.node.ImageManip)
        manip.initialConfig.setOutputSize(input_size[0], input_size[1])
        large_input_shape = (input_size[0] * 2, input_size[1] * 2)

    if input_size[0] < 128 and input_size[1] < 128:
        manip = pipeline.create(dai.node.ImageManip)
        manip.initialConfig.setOutputSize(input_size[0], input_size[1])
        large_input_shape = (input_size[0] * 4, input_size[1] * 4)

    parsing_nn_class = (
        ParsingNeuralNetwork if args.native_parsers else HostParsingNeuralNetwork
    )

    if manip:
        camera_node.requestOutput(large_input_shape, type=image_type, fps=20.0).link(
            manip.inputImage
        )
        nn_w_parser = pipeline.create(parsing_nn_class).build(
            manip.out,
            nn_archive,
        )
        logger.debug(f"(5) ImageManip and {parsing_nn_class.__name__} nodes created.")
    else:
        nn_w_parser = pipeline.create(parsing_nn_class).build(
            camera_node, nn_archive, fps=20.0
        )
        logger.debug(f"(5) {parsing_nn_class.__name__} node created.")

    head_indices = nn_w_parser._parsers.keys()

    parser_output_queues = {
        i: nn_w_parser.getOutput(i).createOutputQueue() for i in head_indices
    }

    logger.debug("(6) Parser output queues created.")

    # A node that throws on the device logs an error and sends no output.
    # Stop on the first such error instead of waiting for the runner's timeout.
    device_errors = []
    device_error_seen = threading.Event()

    def on_device_log(message: dai.LogMessage) -> None:
        if (
            message.level in (dai.LogLevel.ERR, dai.LogLevel.CRITICAL)
            and "Node threw exception" in message.payload
        ):
            device_errors.append(f"[{message.nodeIdName}] {message.payload}")
            device_error_seen.set()

    device.addLogCallback(on_device_log)

    pipeline.start()
    logger.debug("(7) Pipeline started.")

    while pipeline.isRunning():
        logger.debug("(8) Pipeline is running.")
        for head_id in parser_output_queues:
            parser_output = None
            while parser_output is None and not device_error_seen.is_set():
                parser_output = parser_output_queues[head_id].get(timedelta(seconds=1))
            if device_error_seen.is_set():
                logger.error("Device node failed: %s", device_errors[0])
                pipeline.stop()
                device.close()
                exit(10)
            logger.debug(f"Parser output {head_id} - {type(parser_output)}")
        pipeline.stop()

device.close()
