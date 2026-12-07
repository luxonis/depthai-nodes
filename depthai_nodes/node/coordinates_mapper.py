from typing import cast

import depthai as dai

from depthai_nodes.message import Collection, GatheredData
from depthai_nodes.node.base_threaded_host_node import BaseThreadedHostNode
from depthai_nodes.node.utils.message_remapping import remap_message
from depthai_nodes.node.utils.util_constants import _RemappableMessage


class CoordinatesMapper(BaseThreadedHostNode):
    """Remap supported messages into a cached target image transformation.

    The first target message establishes the reference frame. Subsequent messages update
    the cached transformation when available. An on-device Script node forwards only the
    target transformation, timestamps, and an empty image frame to reduce host-device
    traffic.

    ``MessageGroup``, ``Collection``, and ``GatheredData`` items are remapped
    recursively while preserving container timestamps and sequence numbers.
    ``GatheredData.reference_data`` remains unchanged. Supported leaf messages are those
    accepted by ``remap_message``; they must expose
    ``getTransformation()``. Messages without a source transformation pass
    through unchanged.

    Attributes:
        out: Output stream of remapped messages.

    Raises:
        RuntimeError: If constructed on RVC2, or if a target message has no usable
            transformation when processing starts.
        TypeError: If a leaf message with a source transformation has an unsupported
            type.

    Note:
        This temporary host node is intended to be replaced by equivalent functionality
        in DepthAI's ``ImageAlign`` node.
    """

    SCRIPT_CONTENT = """
# Strip ImgFrame image data and send only ImgTransformation
# Reduces the amount of date being sent between host and device

try:
    while True:
        message = node.inputs['message'].get()
        transformation = message.getTransformation()
        empty_frame = ImgFrame()
        empty_frame.setTransformation(transformation)
        empty_frame.setTimestamp(message.getTimestamp())
        empty_frame.setTimestampDevice(message.getTimestampDevice())
        node.outputs['transformation'].send(empty_frame)
except Exception as e:
    node.warn(str(e))
"""

    def __init__(self) -> None:
        super().__init__()
        if self._platform == dai.Platform.RVC2:
            raise RuntimeError(
                "CoordinatesMapper node is currently not supported on RVC2."
            )
        self._to_transformation_input = self.createInput()
        self._from_transformation_input = self.createInput()
        self._out = self.createOutput()
        self._cached_transformation: dai.ImgTransformation | None = None

    @property
    def out(self) -> dai.Node.Output:
        """Return the remapped output stream."""
        return self._out

    def build(
        self,
        toTransformationInput: dai.Node.Output,
        fromTransformationInput: dai.Node.Output,
    ) -> "CoordinatesMapper":
        """Connect the target and source streams used for coordinate remapping.

        Args:
            toTransformationInput: Stream providing messages whose transformation
                defines the target reference frame.
            fromTransformationInput: Stream providing messages whose coordinates should
                be remapped.

        Returns:
            The configured node instance.
        """
        script = self.getParentPipeline().create(dai.node.Script)
        script.setScript(self.SCRIPT_CONTENT)
        toTransformationInput.link(script.inputs["message"])
        script.outputs["transformation"].setPossibleDatatypes(
            [(dai.DatatypeEnum.ImgFrame, True)]
        )
        script.outputs["transformation"].link(self._to_transformation_input)
        fromTransformationInput.link(self._from_transformation_input)
        self._logger.debug("CoordinatesMapper built")
        return self

    def run(self) -> None:
        """Cache the latest target transformation and remap incoming messages."""
        first_target_msg = self._to_transformation_input.get()
        self._cached_transformation = self._extract_transformation(first_target_msg)
        while self.isRunning():
            new_target_msg = self._to_transformation_input.tryGet()
            if new_target_msg is not None:
                self._cached_transformation = self._extract_transformation(
                    new_target_msg
                )
            from_transformation_msg = self._from_transformation_input.get()
            remapped_message = self._remap_message(
                msg=from_transformation_msg,
                to_transformation=self._cached_transformation,
            )
            self.out.send(remapped_message)

    def _extract_transformation(
        self, to_transformation_msg: dai.ADatatype
    ) -> dai.ImgTransformation:
        try:
            to_transformation = cast(
                dai.Transformable, to_transformation_msg
            ).getTransformation()
        except Exception as e:
            raise RuntimeError(
                "Could not get transformation from `to_transformation_msg` message. Message doesn't have the `getTransformation()` method."
            ) from e
        if to_transformation is None:
            raise RuntimeError(
                "Received `to_transformation_msg` message without transformation. The `getTransformation()` method returns None."
            )
        return to_transformation

    def _remap_message(
        self, msg: dai.ADatatype, to_transformation: dai.ImgTransformation
    ) -> dai.ADatatype:
        if isinstance(msg, dai.MessageGroup):
            new_msg_group = dai.MessageGroup()
            for name in msg.getMessageNames():
                new_msg = self._remap_message(msg[name], to_transformation)
                new_msg_group[name] = new_msg
            new_msg_group.setTimestamp(msg.getTimestamp())
            new_msg_group.setSequenceNum(msg.getSequenceNum())
            new_msg_group.setTimestampDevice(msg.getTimestampDevice())
            return new_msg_group
        elif isinstance(msg, GatheredData):
            remapped_msgs = []
            for m in msg.items:
                remapped_msg = self._remap_message(
                    msg=m, to_transformation=to_transformation
                )
                remapped_msgs.append(remapped_msg)
            new_gathered_data = GatheredData(
                items=remapped_msgs, reference_data=msg.reference_data
            )
            new_gathered_data.setTimestamp(msg.getTimestamp())
            new_gathered_data.setSequenceNum(msg.getSequenceNum())
            new_gathered_data.setTimestampDevice(msg.getTimestampDevice())
            return new_gathered_data
        elif isinstance(msg, Collection):
            remapped_msgs = []
            for m in msg.items:
                remapped_msg = self._remap_message(
                    msg=m, to_transformation=to_transformation
                )
                remapped_msgs.append(remapped_msg)
            new_collection = Collection(items=remapped_msgs)
            new_collection.setTimestamp(msg.getTimestamp())
            new_collection.setSequenceNum(msg.getSequenceNum())
            new_collection.setTimestampDevice(msg.getTimestampDevice())
            return new_collection
        msg = cast(dai.Buffer, msg)
        from_transformation = cast(dai.Transformable, msg).getTransformation()
        if from_transformation is None:
            return msg

        try:
            remapped_msg = remap_message(
                message=cast(_RemappableMessage, msg),
                from_transformation=from_transformation,
                to_transformation=to_transformation,
            )
        except TypeError as e:
            self._logger.error(e)
            remapped_msg = msg
        cast(dai.Transformable, remapped_msg).setTransformation(to_transformation)
        remapped_msg.setTimestamp(msg.getTimestamp())
        remapped_msg.setSequenceNum(msg.getSequenceNum())
        remapped_msg.setTimestampDevice(msg.getTimestampDevice())
        return remapped_msg
