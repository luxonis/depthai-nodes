from typing import cast

import depthai as dai

from depthai_nodes.node.base_threaded_host_node import BaseThreadedHostNode
from depthai_nodes.node.coordinates_mapper import CoordinatesMapper
from depthai_nodes.node.parsing_neural_network import ParsingNeuralNetwork


class ExtendedNeuralNetwork(BaseThreadedHostNode):
    """A high-level host node that performs neural network inference with automatic
    input resizing and optional coordinate remapping.

    ``ExtendedNeuralNetwork`` is a convenience wrapper around an internal
    ``ParsingNeuralNetwork`` node. It handles:

    - Model loading from HubAI slug, ``dai.NNModelDescription``,
      or ``dai.NNArchive``.
    - Automatic input resizing to match the neural network input resolution.
    - Optional coordinate remapping when the input is not a camera node.

    Two input modes are supported:

    - **Camera input**: When ``inputImage`` is a ``dai.node.Camera``,
      the node requests a resized output directly from the camera using the appropriate
      hardware resize mode. In this case, the neural network outputs are already aligned
      with the original image coordinates and no additional mapping is required.

    - **Generic stream input**: When ``inputImage`` is a
      ``dai.Node.Output``, an internal ``dai.node.ImageManip`` node resizes frames to
      the network's expected input size. A ``CoordinatesMapper`` node is then inserted
      to map neural network outputs back to the original image coordinate space.

    The node exposes neural network outputs via ``out``, and passthrough frames via
    ``passthrough``.

    Note:
        - This node is currently not supported on the RVC2 platform.
        - When a non-camera input is used, an additional ImageManip node
          is inserted into the pipeline.
        - Coordinate remapping is performed automatically when resizing
          occurs outside of a camera node.

    Outputs:

    * ``out : dai.Node.Output``: Parsed neural network output stream. If coordinate
      remapping is required, this stream contains remapped results.
    * ``outputs : dai.Node.Output``: Alias for ``out`` or the raw neural network
      outputs, depending on input mode.
    * ``passthrough : dai.Node.Output``: Passthrough stream from the underlying neural
      network node.

    See also:

    ParsingNeuralNetwork
        Node responsible for running inference and parsing results.
    CoordinatesMapper
        Node used to remap output coordinates when resizing is applied.
    dai.node.ImageManip
        Node used for resizing when input is not a camera node.
    """

    _RESIZE_MODE_MAP = {
        dai.ImageManipConfig.ResizeMode.CENTER_CROP: dai.ImgResizeMode.CROP,
        dai.ImageManipConfig.ResizeMode.LETTERBOX: dai.ImgResizeMode.LETTERBOX,
        dai.ImageManipConfig.ResizeMode.STRETCH: dai.ImgResizeMode.STRETCH,
        dai.ImageManipConfig.ResizeMode.NONE: dai.ImgResizeMode.STRETCH,
    }

    def __init__(self) -> None:
        super().__init__()
        if self._platform == dai.Platform.RVC2:
            raise RuntimeError(
                "ExtendedNeuralNetwork node is currently not supported on RVC2."
            )
        self._has_camera_node_as_input = False
        self._nn: ParsingNeuralNetwork | None = None
        self._coordinates_mapper: CoordinatesMapper | None = None

    @property
    def out(self) -> dai.Node.Output | None:
        """Return the primary parsed output stream."""
        if not self._nn:
            return None
        if self._has_camera_node_as_input:
            return self._nn.out
        else:
            assert self._coordinates_mapper is not None
            return self._coordinates_mapper.out

    @property
    def outputs(self) -> dai.Node.Output | None:
        """Return the multi-head output stream when available."""
        if not self._nn:
            return None
        if self._has_camera_node_as_input:
            return self._nn.outputs
        else:
            assert self._coordinates_mapper is not None
            return self._coordinates_mapper.out

    @property
    def passthrough(self) -> dai.Node.Output | None:
        """Return the passthrough stream from the underlying NN node."""
        if not self._nn:
            return None
        return self._nn.passthrough

    def build(
        self,
        inputImage: dai.node.Camera | dai.Node.Output,
        nnSource: dai.NNModelDescription | dai.NNArchive | str,
        resizeMode: dai.ImageManipConfig.ResizeMode = dai.ImageManipConfig.ResizeMode.CENTER_CROP,
    ) -> "ExtendedNeuralNetwork":
        """Build the internal inference pipeline.

        Args:
            inputImage: Source of input frames. Camera nodes are resized on-device by
                the camera; generic outputs are resized via an internal ImageManip.
            nnSource: HubAI model slug, dai.NNModelDescription, or dai.NNArchive.
            resizeMode: Resize strategy used when adapting frames to the network input
                shape.

        Returns:
            The configured node instance.

        Raises:
            ValueError: If ``nnSource`` is not an archive, model description, or Model
                Zoo slug, or the archive has no image input dimensions.
        """

        if isinstance(nnSource, str):
            nnSource = dai.NNModelDescription(nnSource)
        if isinstance(nnSource, dai.NNModelDescription):
            if not nnSource.platform:
                nnSource.platform = self._platform.name
            nn_archive = dai.NNArchive(dai.getModelFromZoo(nnSource))
        elif isinstance(nnSource, dai.NNArchive):
            nn_archive = nnSource
        else:
            raise ValueError(
                "nnSource must be either a NNModelDescription, NNArchive, or a string representing HubAI model slug."
            )
        nn_w = nn_archive.getInputWidth()
        nn_h = nn_archive.getInputHeight()
        if nn_w is None or nn_h is None:
            raise ValueError("NN archive must define an image input width and height")
        if isinstance(inputImage, dai.node.Camera):
            image_out = inputImage.requestOutput(
                size=(nn_w, nn_h),
                type=self.IMG_FRAME_TYPES[self._platform],
                resizeMode=self._RESIZE_MODE_MAP[resizeMode],
            )
            self._has_camera_node_as_input = True
        else:
            manip = self.getParentPipeline().create(dai.node.ImageManip)
            manip.setMaxOutputFrameSize(nn_w * nn_h * 3)
            manip.initialConfig.setFrameType(self.IMG_FRAME_TYPES[self._platform])
            manip.initialConfig.setOutputSize(w=nn_w, h=nn_h, mode=resizeMode)
            inputImage.link(manip.inputImage)
            image_out = manip.out

        self._nn = (
            self.getParentPipeline()
            .create(ParsingNeuralNetwork)
            .build(input=image_out, nnSource=nn_archive)
        )

        try:
            nn_output = self._nn.out
        except RuntimeError:
            nn_output = self._nn.outputs

        if not self._has_camera_node_as_input:
            self._coordinates_mapper = (
                self.getParentPipeline()
                .create(CoordinatesMapper)
                .build(
                    toTransformationInput=cast(dai.Node.Output, inputImage),
                    fromTransformationInput=nn_output,
                )
            )

        self._logger.debug("ExtendedNeuralNetwork built")
        return self

    def run(self):
        """No-op required by ``BaseThreadedHostNode``."""
        pass
