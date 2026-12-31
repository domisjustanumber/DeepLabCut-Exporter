# DeepLabCut plugin

This folder is a converter plugin of FreeMoCap. It asks for the folder of a DeepLabCut (DLC) project, converts the trained network
to ONNX on the CPU, compares the result with DLC, and gives FreeMoCap a model and a pipeline. Run each command from this folder.

| File | Role |
|---|---|
| `deeplabcut_plugin/__main__.py` | The conversation with the user |
| `deeplabcut_plugin/project.py` | Reads the project, with no DLC |
| `deeplabcut_plugin/convert.py` | The convert step. It knows nothing about FreeMoCap. |
| `deeplabcut_plugin/compare.py` | The comparison with DLC |
| `deeplabcut_plugin/describe.py` | Writes the sidecar, the landmark schema and the pipeline |

[ADR-2PCW](../decisions/entries/2PCW-the-conversion-its-limits-and-a-project-of-somebody-else.md) gives the rules of the
conversion.

## Run it without FreeMoCap

Write the answers of the user into `answers.json`:

```json
{"answers": [{"folder": "C:/projects/mouse"}, {"name": "My mouse", "license": "MIT"}]}
```

Then install the two environments and start the test host. It writes the files into the folder `result`:

```sh
uv sync --frozen
uv run --frozen --project .. python -m freemocap_plugin_kit.test_host . --answers answers.json --keep result
```

## Test it

`uv run --frozen pytest` takes about 2 minutes. It needs the environment of the root folder too (`uv sync --frozen` there).

## Make the zip of a release

```sh
uv run --frozen python -m freemocap_plugin_kit.pack . <output folder>
```
