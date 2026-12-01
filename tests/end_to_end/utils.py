import depthai as dai


def get_inputs_from_archive(nn_archive: dai.NNArchive) -> list:
    """Get all inputs from NN archive."""
    try:
        inputs = nn_archive.getConfig().model.inputs
    except AttributeError:
        print(
            "This NN archive does not have an input shape. Please use NN archives that have input shapes."
        )
        exit(1)

    return inputs


def get_input_shape(nn_archive: dai.NNArchive) -> tuple[int, int]:
    """Get the input shape of the model from the NN archive."""
    inputs = get_inputs_from_archive(nn_archive)

    if len(inputs) > 1:
        raise ValueError(
            "This model has more than one input. Currently, only models with one input are supported."
        )

    try:
        if inputs[0].layout == "NCHW":
            input_shape = inputs[0].shape[2:][::-1]
        elif inputs[0].layout == "NHWC":
            input_shape = inputs[0].shape[1:3][::-1]
        else:
            raise ValueError(
                "This model has an unsupported layout. Currently, only NCHW and NHWC layouts are supported."
            )
    except AttributeError:
        print(
            "This NN archive does not have an input shape. Please use NN archives that have input shapes."
        )
        exit(1)

    return input_shape


def get_num_inputs(nn_archive: dai.NNArchive) -> int:
    """Get the number of inputs of the model from the NN archive."""
    inputs = get_inputs_from_archive(nn_archive)

    return len(inputs)


def get_unsupported_reason(
    nn_archive: dai.NNArchive, *, native_parsers: bool = False
) -> str | None:
    model = nn_archive.getConfig().model
    if not model.inputs:
        raise ValueError("NN archive must have inputs")
    if not any(head.parser for head in model.heads or []):
        return "NN archive does not define a parser."
    if len(model.inputs) > 1:
        return "The generic camera test requires a single input."
    if (
        model.inputs[0].layout not in {"NCHW", "NHWC"}
        or len(model.inputs[0].shape) != 4
    ):
        return "The generic camera test requires a four-dimensional NCHW or NHWC input."
    if not native_parsers and any(head.parser == "SSD" for head in model.heads):
        return "SSD has no host parser implementation in depthai-nodes."
    return None
