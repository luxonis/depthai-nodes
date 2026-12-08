from typing import Any, cast

import depthai as dai
import numpy as np

from depthai_nodes.message.creators import create_classification_sequence_message
from depthai_nodes.node.parsers.utils.classification_sequence import (
    compute_classification_sequence_scores,
)

from .classification import ClassificationParser


class ClassificationSequenceParser(ClassificationParser):
    """Postprocessing logic for a classification sequence model. The model predicts the
    classes multiple times and returns a list of predicted classes, where each item
    corresponds to the relative step in the sequence. In addition to time series
    classification, this parser can also be used for text recognition models where words
    can be interpreted as a sequence of characters (classes).

    Attributes:
        output_layer_name (``str``): Name of the output layer relevant to the parser.
        classes (``list[str]``): List of available classes for the model.
        is_softmax (``bool``): If False, the scores are converted to probabilities using
            softmax function.
        ignored_indexes (``list[int]``): List of indexes to ignore during classification
            generation (e.g., background class, blank space).
        remove_duplicates (``bool``): If True, removes consecutive duplicates from the
            sequence.
        concatenate_classes (``bool``): If True, concatenates consecutive words based on
            the predicted spaces.

    Output messages:

    **Type**: dai.beta.Classifications

    **Description**:
        An object with attributes ``classes`` and ``scores``. ``classes`` is a list
        containing the predicted classes. ``scores`` is a list of corresponding
        probability scores.
    """

    def __init__(
        self,
        output_layer_name: str = "",
        classes: list[str] | None = None,
        is_softmax: bool = True,
        ignored_indexes: list[int] | None = None,
        remove_duplicates: bool = False,
        concatenate_classes: bool = False,
    ) -> None:
        """Initializes the parser node.

        Args:
            output_layer_name: Name of the output layer relevant to the parser.
            classes: List of available classes for the model.
            ignored_indexes: List of indexes to ignore during classification generation
                (e.g., background class, blank space).
            is_softmax: If False, the scores are converted to probabilities using
                softmax function.
            remove_duplicates: If True, removes consecutive duplicates from the
                sequence.
            concatenate_classes: If True, concatenates consecutive words based on the
                predicted spaces.
        """
        super().__init__(
            output_layer_name=output_layer_name, classes=classes, is_softmax=is_softmax
        )

        self.ignored_indexes = ignored_indexes if ignored_indexes is not None else []
        self.remove_duplicates = remove_duplicates
        self.concatenate_classes = concatenate_classes
        self._logger.debug(
            f"ClassificationSequenceParser initialized with output_layer_name='{output_layer_name}', classes={classes}, is_softmax={is_softmax}, ignored_indexes={ignored_indexes}, remove_duplicates={remove_duplicates}, concatenate_classes={concatenate_classes}"
        )

    def setRemoveDuplicates(self, remove_duplicates: bool) -> None:
        """Sets the remove_duplicates flag for the classification sequence model.

        Args:
            remove_duplicates: If True, removes consecutive duplicates from the
                sequence.
        """
        if not isinstance(remove_duplicates, bool):
            raise ValueError("remove_duplicates must be a boolean.")
        self.remove_duplicates = remove_duplicates
        self._logger.debug(f"Remove duplicates set to {remove_duplicates}")

    def setIgnoredIndexes(self, ignored_indexes: list[int]) -> None:
        """Sets the ignored_indexes for the classification sequence model.

        Args:
            ignored_indexes: A list of indexes to ignore during classification
                generation.
        """
        if not isinstance(ignored_indexes, list):
            raise ValueError("Ignored indexes must be a list.")
        if not all(isinstance(index, int) for index in ignored_indexes):
            raise ValueError("All ignored indexes must be integers.")
        self.ignored_indexes = ignored_indexes
        self._logger.debug(f"Ignored indexes set to {ignored_indexes}")

    def setConcatenateClasses(self, concatenate_classes: bool) -> None:
        """Sets the concatenate_classes flag for the classification sequence model.

        Args:
            concatenate_classes: If True, concatenates consecutive classes into a single
                string. Used mostly for text processing.
        """
        if not isinstance(concatenate_classes, bool):
            raise ValueError("concatenate_classes must be a boolean.")
        self.concatenate_classes = concatenate_classes
        self._logger.debug(f"Concatenate classes set to {concatenate_classes}")

    def build(self, head_config: dict[str, Any]) -> "ClassificationSequenceParser":
        """Configures the parser.

        Args:
            head_config: The head configuration for the parser. The required keys are
                ``classes``, ``n_classes``, and ``is_softmax``. In addition to these,
                there are three optional keys that are mostly used for text processing:
                ``ignored_indexes``, ``remove_duplicates`` and ``concatenate_classes``.

        Returns:
            Returns the instantiated parser with the correct configuration.
        """
        super().build(head_config)
        self.ignored_indexes = head_config.get("ignored_indexes", [])
        self.remove_duplicates = head_config.get(
            "remove_duplicates", self.remove_duplicates
        )
        self.concatenate_classes = head_config.get(
            "concatenate_classes", self.concatenate_classes
        )

        self._logger.debug(
            f"ClassificationSequenceParser built with ignored_indexes={self.ignored_indexes}, remove_duplicates={self.remove_duplicates}, concatenate_classes={self.concatenate_classes}"
        )

        return self

    def run(self):
        """Read queued network outputs, parse them, and emit results while running.

        The pipeline invokes this processing loop. It exits when the input queue closes
        or the node stops.
        """
        self._logger.debug("ClassificationSequenceParser run started")
        while self.isRunning():
            try:
                output: dai.NNData = cast(dai.NNData, self.input.get())

            except dai.MessageQueue.QueueException:  # pyright: ignore[reportGeneralTypeIssues]  # SDK stub omits Exception base.
                break

            scores = self.extract(output)
            scores = self.compute(scores, is_softmax=self.is_softmax)
            self.emit(output, scores)

    def extract(self, output: dai.NNData) -> np.ndarray:
        """Select and dequantize the model tensors needed for parsing.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.

        Returns:
            Dequantized float32 sequence score tensor. Class names must have been
            configured.

        Raises:
            ValueError: If no output name is configured and the message does not contain
                exactly one layer, or configured class requirements are not met.
        """
        layers = output.getAllLayerNames()
        self._logger.debug(f"Processing input with layers: {layers}")
        if len(layers) == 1 and self.output_layer_name == "":
            self.output_layer_name = layers[0]
        elif len(layers) != 1 and self.output_layer_name == "":
            raise ValueError(
                f"Expected 1 output layer, got {len(layers)} layers. Please provide the output_layer_name."
            )

        if self.n_classes == 0:
            raise ValueError("Classes must be provided for classification.")

        return cast(
            np.ndarray, output.getTensor(self.output_layer_name, dequantize=True)
        ).astype(np.float32)

    @staticmethod
    def compute(scores: np.ndarray, *, is_softmax: bool = True) -> np.ndarray:
        """Compute parser results from extracted tensors without sending messages.

        Args:
            scores: Scores or logits of shape ``(steps, classes)``, ``(1, steps,
                classes)``, or ``(steps, classes, 1)``.
            is_softmax: Whether scores already contain probabilities. If false, apply
                softmax.

        Returns:
            Float32 array of shape ``(steps, classes)``. Softmax, when requested, runs
            over classes independently for each step.

        Note:
            Uses
            `depthai_nodes.node.parsers.utils.classification_sequence.compute_classification_sequence_scores`;
            see that helper for tensor layout and validation details.
        """
        return compute_classification_sequence_scores(scores, is_softmax=is_softmax)

    def emit(self, output: dai.NNData, scores: np.ndarray) -> None:
        """Create a ``dai.beta.Classifications`` message and send it on ``out``.

        Copies source timestamps and sequence number, and carries the source image
        transformation when present.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.
            scores: Per-step class probabilities of shape ``(steps, classes)``.
        """
        msg = create_classification_sequence_message(
            classes=self.classes,
            scores=scores,
            remove_duplicates=self.remove_duplicates,
            ignored_indexes=self.ignored_indexes,
            concatenate_classes=self.concatenate_classes,
        )
        msg.setTimestamp(output.getTimestamp())
        msg.setSequenceNum(output.getSequenceNum())
        msg.setTimestampDevice(output.getTimestampDevice())
        transformation = output.getTransformation()
        if transformation is not None:
            msg.setTransformation(transformation)

        self._logger.debug(f"Created message with {len(msg.classes)} classes")
        self.out.send(msg)
        self._logger.debug("Classification message sent successfully")
