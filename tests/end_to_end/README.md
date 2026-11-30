# End-to-end tests

This directory contains end-to-end tests for DepthAI. These tests are designed to run on a real device and test the complete pipeline with camera, neural network, and parsers from depthai-nodes.
The broad model suite uses `HostParsingNeuralNetwork` to run models with parser implementations from depthai-nodes and verify that a parsed message is returned. Models such as SSD that do not have a depthai-nodes parser implementation are skipped during archive preparation. A smaller native-parser smoke suite also runs `ParsingNeuralNetwork` with YuNet, YOLOv6, and selfie segmentation on each selected platform. This covers a beta parser, native detection, and native segmentation without doubling the complete model matrix. If an error is raised during the process, the test will fail.

## Platform-specific model selection

The full suite discovers public models from `HUBAI_TEAM_SLUG` using `hubai-sdk`.
It selects available NN archive instances for each requested platform, rather
than pairing every Zoo variant with every device. RVC2 and RVC4 therefore have
separate lists, including when both platforms are requested in one invocation.
ONNX-only variants, empty variants, and variants with no available export for a
platform are excluded before pytest runs.

For each variant/platform pair, the newest available NN archive export is
selected once, regardless of how many historical variant versions exist. The
selected model reference includes the export hash, so `getModelFromZoo()`
downloads that exact artifact. XFeat is excluded because it requires a reference
frame or second camera; ConvNeXt remains included. Exclusions are logged.

Release lists in `supported_models.json` and `-p` parser selection restrict this
platform-specific catalog. Explicit `-m` requests bypass automatic discovery;
an unavailable requested model fails instead of being silently dropped. The
three fixed native-parser smoke models continue to run on each selected platform.
The optional `-p` filter reads archive configs through the SDK and requires access
to the Hub config endpoint; discovery errors fail instead of silently omitting models.

SDK/API errors and an empty selection fail the run. SDK 0.3.4 does not expose
cursor pagination through its list methods, so variants and instances are queried
per model; reaching the 1000-item limit fails explicitly rather than silently
truncating coverage. The SDK is a test dependency, installed through
`requirements-dev.txt`, and does not replace DepthAI's archive downloader.
Linux HIL jobs build the checked-out Dockerfile and install the selected branch's
development requirements after checkout, so new dependencies do not require a separately
published testing image.

## Model preparation and pipeline execution

For each Zoo model, pytest first runs `download_model.py` in a separate subprocess.
It calls `dai.getModelFromZoo(..., useCached=False)` for the selected platform and
validates the downloaded file with `dai.NNArchive`. This stage has a 120-second
timeout and does not open a device. The archive path is passed through a temporary
result file so download logs remain visible in the test output.

After preparation succeeds, pytest passes the local archive to `manual.py -nn`.
Device connection, pipeline setup, and receipt of parser output have their own
120-second timeout. Tests given a local archive bypass the download stage.
Both host-parser and native-parser tests use this flow.

Download errors, preparation timeouts, and invalid archives fail the test; they
are not treated as unsupported-model skips. Preparation failures prevent the
pipeline subprocess from starting. Pipeline timeouts are reported separately.
The downloaded archive is checked before opening a device. Known limitations of
the generic camera test (multiple inputs, unsupported input layouts, and SSD host
parsing) are explicitly skipped at this stage, with a reason. Malformed configs
and archive/platform mismatches fail. Device connection errors and unexpected
parser/input failures during pipeline execution also fail. Explicit XFeat
requests retain the existing named exclusion; automatic discovery excludes
XFeat before scheduling tests.

The standalone `manual.py -m` debugging command still downloads and runs in one
process; the separate deadlines apply to the pytest runner.

## Running the tests on GitHub Actions

You can manually trigger the Github action to run the HIL tests. There is a workflow parameter `additional-parameter` that can be used to specify the desired test. Default is `-all`. The available options are: `-all`, `-p <parser_name>`, `-m <model_1> <model_2> ...`, `-nn <path_to_archive_1> <path_to_archive_2> ...`. You can also specify with branch or release you want to run the tests on. The default is `main` - main branch of the repository.

### Required parameters

There are 3 required parameters that need to be set when triggering the Github action:

- `additional-parameter`: The parameter that specifies the desired test. Default is `-all` which runs tests on all public models. The available options are: `-all`, `-p <parser_name>`, `-m <model_1> <model_2> ...`.
- `depthai-nodes-version`: The branch or release on which the tests will be run. Default is `main`.
- `depthai-version`: The version of DepthAI that will be used for the tests. Default is `3.12.0`.

## Running the tests locally

Currently, you must specify the device IP address in the ENV variables: `RVC2_IP` and `RVC4_IP`. If the ENV variable is empty the script will take the connected device via USB. For sending requests to HubAI you also need to specify `HUBAI_TEAM_SLUG` and `HUBAI_API_KEY` ENV variables.
For running the tests locally you can use `main.py` script. You can specify the models from ZOO or specify the path to the local NN archive paths. If you want to test all available models you can use `--all` flag and for testing specific parser on all models you can use `--parser` or `-p` flag.

Test all public models from the ZOO:

```bash
python main.py --all
```

Test specific models from the ZOO:

```bash
python main.py -m <model_1> <model_2> ...
```

Test local NN archives:

```bash
python main.py -nn <path_to_archive_1> <path_to_archive_2> ...
```

Test specific parser on all models:

```bash
python main.py -p <parser_name>
```

You can also run `manual.py` with `-m` or `-nn` if you want to debug a parser quickly (without pytest). Pass `--native-parsers` to exercise `ParsingNeuralNetwork`; without it, the script uses `HostParsingNeuralNetwork`. By specifying `-ip`, you can connect to a specific device by IP or MXID.

## Limitations

Some models are not yet fully supported because either DAI can not produce required camera output (unsupported format) or the model requires multiple cameras.
