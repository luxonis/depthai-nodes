from dataclasses import dataclass

import depthai as dai
import numpy as np

from depthai_nodes.node.base_threaded_host_node import BaseThreadedHostNode


@dataclass
class TilingCfg:
    """Configuration shared by tiling geometry and ImageManip generation.

    Attributes:
        overlap: Fractional overlap between adjacent cells, in [0, 1).
        gridSize: Grid dimensions as ``(columns, rows)``.
        canvasShape: Source canvas size as ``(width, height)`` pixels.
        resizeShape: Output crop size as ``(width, height)`` pixels.
        resizeMode: ImageManip resizing policy for each crop.
        globalDetection: Prepend a crop covering the entire canvas when true.
        gridMatrix: Optional row-major grid labels. Four-connected cells with equal
            labels are merged into their enclosing rectangle.
    """

    overlap: float
    gridSize: tuple[int, int]
    canvasShape: tuple[int, int]
    resizeShape: tuple[int, int]
    resizeMode: dai.ImageManipConfig.ResizeMode
    globalDetection: bool
    gridMatrix: np.ndarray | list | None


class Tiling(BaseThreadedHostNode):
    """Emit groups of ImageManip crop configurations at startup and on updates.

    ``build()`` stores the initial configuration. When the pipeline invokes
    ``run()``, the node sends the first ``dai.MessageGroup``. Each call to
    ``updateTilingConfig()`` recomputes and sends another group. Keys are
    zero-based string indexes. There is no trigger input.

    Use with ``FrameCropper.fromManipConfigs(waitForConfig=False)`` to reuse the
    latest group for subsequent frames.

    Attributes:
        out: Stream of crop-configuration groups.
        tilePositions: Computed pixel rectangles after optional cell grouping.
        tileCount: Grid-cell count plus the optional full-image crop; grouping
            may make this differ from the actual number of output crops.
    """

    def __init__(self) -> None:
        super().__init__()

        self._cfg_out = self.createOutput()
        self._cfg_out.setPossibleDatatypes([(dai.DatatypeEnum.MessageGroup, True)])
        self._tiling_cfg: TilingCfg | None = None
        self._logger.debug("Tiling initialized")

    @property
    def out(self) -> dai.Node.Output:
        """Return the output stream of tile configuration groups."""
        return self._cfg_out

    @property
    def tileCount(self) -> int:
        """Return the number of tiles in the current configuration."""
        if self._tiling_cfg is None:
            raise RuntimeError("Tiling was not built yet. Call `build()` first.")
        return self._tiling_cfg.gridSize[0] * self._tiling_cfg.gridSize[1] + int(
            self._tiling_cfg.globalDetection
        )

    @property
    def tilePositions(self) -> list[tuple[int, int, int, int]]:
        """Return crop rectangles as ``(xmin, ymin, xmax, ymax)`` pixel bounds.

        Requires ``build()`` first. Includes the full canvas first when global
        detection is enabled, followed by the computed cell or group rectangles.
        """
        if self._tiling_cfg is None:
            raise RuntimeError("Tiling was not built yet. Call `build()` first.")
        return self._computeTilePositions(tiling_cfg=self._tiling_cfg)

    def updateTilingConfig(
        self,
        overlap: float | None = None,
        gridSize: tuple[int, int] | None = None,
        canvasShape: tuple[int, int] | None = None,
        resizeShape: tuple[int, int] | None = None,
        resizeMode: dai.ImageManipConfig.ResizeMode | None = None,
        globalDetection: bool | None = None,
        gridMatrix: np.ndarray | list | None | None = None,
    ) -> None:
        """Update selected settings and immediately emit a new configuration group.

        Args:
            overlap: Fractional overlap between adjacent cells, in [0, 1). ``None``
                preserves the current value.
            gridSize: Grid dimensions as ``(columns, rows)``. ``None`` preserves the
                current value.
            canvasShape: Source canvas size as ``(width, height)`` pixels. ``None``
                preserves the current value.
            resizeShape: Output crop size as ``(width, height)`` pixels. ``None``
                preserves the current value.
            resizeMode: ImageManip resizing policy for each crop. ``None`` preserves the
                current value.
            globalDetection: Prepend a crop covering the entire canvas when true.
                ``None`` preserves the current value.
            gridMatrix: Optional row-major grid labels. Four-connected cells with equal
                labels are merged into their enclosing rectangle. ``None`` preserves the
                current value.

        Raises:
            RuntimeError: If ``build()`` has not been called.
            ValueError: If overlap is outside [0, 1) or the grid matrix dimensions
                disagree with ``gridSize``.

        Note:
            Updates mutate the stored configuration before crop validation. ``None``
            cannot be used to clear an existing grid matrix.
        """
        if self._tiling_cfg is None:
            raise RuntimeError("Tiling was not built yet. Call `build()` first.")

        if overlap is not None:
            self._tiling_cfg.overlap = overlap
        if gridSize is not None:
            self._tiling_cfg.gridSize = gridSize
        if canvasShape is not None:
            self._tiling_cfg.canvasShape = canvasShape
        if resizeShape is not None:
            self._tiling_cfg.resizeShape = resizeShape
        if resizeMode is not None:
            self._tiling_cfg.resizeMode = resizeMode
        if globalDetection is not None:
            self._tiling_cfg.globalDetection = globalDetection
        if gridMatrix is not None:
            self._tiling_cfg.gridMatrix = gridMatrix

        self._process_tiling_config()

    def build(
        self,
        overlap: float,
        gridSize: tuple[int, int],
        canvasShape: tuple[int, int],
        resizeShape: tuple[int, int],
        resizeMode: dai.ImageManipConfig.ResizeMode,
        globalDetection: bool = False,
        gridMatrix: np.ndarray | list | None = None,
    ) -> "Tiling":
        """Store the initial configuration for emission when the pipeline starts.

        Args:
            overlap: Fractional overlap between adjacent cells, in [0, 1).
            gridSize: Grid dimensions as ``(columns, rows)``.
            canvasShape: Source canvas size as ``(width, height)`` pixels.
            resizeShape: Output crop size as ``(width, height)`` pixels.
            resizeMode: ImageManip resizing policy for each crop.
            globalDetection: Prepend a crop covering the entire canvas when true.
            gridMatrix: Optional row-major grid labels. Four-connected cells with equal
                labels are merged into their enclosing rectangle.

        Returns:
            This node. Crop generation and validation occur when it runs.
        """
        self._tiling_cfg = TilingCfg(
            overlap=overlap,
            gridSize=gridSize,
            canvasShape=canvasShape,
            resizeShape=resizeShape,
            resizeMode=resizeMode,
            globalDetection=globalDetection,
            gridMatrix=gridMatrix,
        )
        self._logger.debug(
            "Tiling built with overlap=%s, gridSize=%s, canvasShape=%s, resizeShape=%s, globalDetection=%s",
            overlap,
            gridSize,
            canvasShape,
            resizeShape,
            globalDetection,
        )
        return self

    def run(self) -> None:
        """Compute and send the initial crop-configuration group once."""
        self._process_tiling_config()

    def _process_tiling_config(self) -> None:
        if self._tiling_cfg is None:
            raise RuntimeError("Tiling was not built yet. Call `build()` first.")
        tile_positions = self._computeTilePositions(tiling_cfg=self._tiling_cfg)
        crop_configs = self._generateManipConfigs(
            tile_positions=tile_positions,
            resize_shape=self._tiling_cfg.resizeShape,
            resize_mode=self._tiling_cfg.resizeMode,
        )
        cfg_group = self._createMessageGroup(crop_configs)
        self.out.send(cfg_group)

    def _createMessageGroup(
        self, crop_configs: list[dai.ImageManipConfig]
    ) -> dai.MessageGroup:
        msg_group = dai.MessageGroup()
        for i, cfg in enumerate(crop_configs):
            msg_group[str(i)] = cfg
        return msg_group

    def _computeTilePositions(
        self,
        tiling_cfg: TilingCfg,
    ) -> list[tuple[int, int, int, int]]:
        tile_dims = self._calculateTiles(
            grid_size=tiling_cfg.gridSize,
            canvas_shape=tiling_cfg.canvasShape,
            overlap=tiling_cfg.overlap,
        )
        grid_matrix = tiling_cfg.gridMatrix
        if grid_matrix is None:
            n_tiles_w, n_tiles_h = tiling_cfg.gridSize
            grid_matrix = [
                [j + i * n_tiles_w for j in range(n_tiles_w)] for i in range(n_tiles_h)
            ]
        if tiling_cfg.gridSize != (len(grid_matrix[0]), len(grid_matrix)):
            raise ValueError("Grid matrix dimensions do not match the grid size.")

        n_tiles_w, n_tiles_h = tiling_cfg.gridSize
        img_width, img_height = tiling_cfg.canvasShape
        tile_width, tile_height = tile_dims

        labels = [[-1 for _ in range(n_tiles_w)] for _ in range(n_tiles_h)]
        component_id = 0

        for i in range(n_tiles_h):
            for j in range(n_tiles_w):
                if labels[i][j] != -1:
                    continue

                index_value = grid_matrix[i][j]
                queue = [(i, j)]
                while queue:
                    ci, cj = queue.pop()
                    if labels[ci][cj] != -1:
                        continue
                    if grid_matrix[ci][cj] != index_value:
                        continue

                    labels[ci][cj] = component_id

                    for ni, nj in [
                        (ci - 1, cj),
                        (ci + 1, cj),
                        (ci, cj - 1),
                        (ci, cj + 1),
                    ]:
                        if 0 <= ni < n_tiles_h and 0 <= nj < n_tiles_w:
                            if (
                                labels[ni][nj] == -1
                                and grid_matrix[ni][nj] == index_value
                            ):
                                queue.append((ni, nj))

                component_id += 1

        components = {}
        for i in range(n_tiles_h):
            for j in range(n_tiles_w):
                comp_id = labels[i][j]
                if comp_id not in components:
                    components[comp_id] = []
                components[comp_id].append((i, j))

        tile_positions = []
        if tiling_cfg.globalDetection:
            tile_positions.append((0, 0, img_width, img_height))

        for positions in components.values():
            x1_list = []
            y1_list = []
            x2_list = []
            y2_list = []

            for i, j in positions:
                x1_tile = int(j * tile_width * (1 - tiling_cfg.overlap))
                y1_tile = int(i * tile_height * (1 - tiling_cfg.overlap))
                x2_tile = min(int(x1_tile + tile_width), img_width)
                y2_tile = min(int(y1_tile + tile_height), img_height)

                x1_list.append(x1_tile)
                y1_list.append(y1_tile)
                x2_list.append(x2_tile)
                y2_list.append(y2_tile)

            tile_positions.append(
                (min(x1_list), min(y1_list), max(x2_list), max(y2_list))
            )

        return tile_positions

    def _calculateTiles(
        self,
        grid_size: tuple[int, int],
        canvas_shape: tuple[int, int],
        overlap: float,
    ) -> np.ndarray:
        if not 0 <= overlap < 1:
            raise ValueError("Overlap must be in the range [0,1).")

        n_tiles_w, n_tiles_h = grid_size
        a = np.array(
            [
                [n_tiles_w * (1 - overlap) + overlap, 0],
                [0, n_tiles_h * (1 - overlap) + overlap],
            ]
        )
        b = np.array(canvas_shape)
        return np.linalg.inv(a).dot(b)

    def _generateManipConfigs(
        self,
        tile_positions: list[tuple[int, int, int, int]],
        resize_shape: tuple[int, int],
        resize_mode: dai.ImageManipConfig.ResizeMode,
    ) -> list[dai.ImageManipConfig]:
        return [
            self._getManipConfig(tile_info, resize_shape, resize_mode)
            for tile_info in tile_positions
        ]

    def _getManipConfig(
        self,
        tile_info: tuple[int, int, int, int],
        resize_shape: tuple[int, int],
        resize_mode: dai.ImageManipConfig.ResizeMode,
    ) -> dai.ImageManipConfig:
        x1, y1, x2, y2 = tile_info
        w = x2 - x1
        h = y2 - y1

        cfg = dai.ImageManipConfig()
        cfg.addCrop(x1, y1, w, h)
        cfg.setOutputSize(resize_shape[0], resize_shape[1], resize_mode)
        return cfg
