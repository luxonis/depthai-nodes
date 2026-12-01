# End-to-end tests

This directory contains end-to-end tests for DepthAI. These tests are designed to run on a real device and test the complete pipeline with camera, neural network, and parsers from depthai-nodes.
The broad model suite uses `HostParsingNeuralNetwork` to run models with parser implementations from depthai-nodes and verify that a parsed message is returned. Models such as SSD that do not have a depthai-nodes parser implementation are skipped during archive preparation. A smaller native-parser smoke suite also runs `ParsingNeuralNetwork` with YuNet, YOLOv6, and selfie segmentation on each selected platform. This covers a beta parser, native detection, and native segmentation without doubling the complete model matrix. If an error is raised during the process, the test will fail.

## Model selection and execution

`hubai-sdk` selects public models from `HUBAI_TEAM_SLUG` with available NN archive
exports for the requested platform. Set the team to `luxonis` for official models.
Each variant uses its newest available export, pinned by hash. Release lists and
`-p` narrow this selection; explicit `-m` requests bypass discovery. `-p` cannot
be combined with `-m` or `-nn`.

Zoo archives are downloaded without caching through `getModelFromZoo()` and
validated before opening a device. Preparation and pipeline execution each have
a separate 120-second timeout. Local archives (`-nn`) skip downloading.

Discovery, download (including 404), archive validation, and pipeline errors fail
the test. Archives without parsers, unsupported inputs/layouts, and SSD host parsing
are skipped with a reason. XFeat is excluded because it requires a reference input.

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
