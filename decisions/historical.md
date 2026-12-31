# Decision log: historical entries

<!-- kit:historical-intro -->
These entries are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done`. They are not in the read path. Read an entry here only to find
the reason for a decision. The [index](README.md) has the Active and Proposed entries and the
[Rules](README.md#rules).
<!-- /kit -->

### Historical

| # | Decision | Status |
|---|----------|--------|
| [071F](entries/071F-dependencies-environments-and-folders.md) | skellytracker at a pinned commit; a DLC environment in `training/`; one folder for each training project with scripts | superseded by KCS2 |
| [3Q1M](entries/3Q1M-raw-export-in-one-command.md) | The raw export: one command from the DLC project, ResNet at opset 20 and HRNet at opset 23, fp32 and fp16, with no decode | superseded by NBH8 |
| [5MSJ](entries/5MSJ-the-conversion-in-the-plugin-and-its-comparison.md) | The conversion: three files of the project in; one fp32 and one fp16 file at batch 3 out; the comparison with DLC before the model is handed over | superseded by 2PCW |
| [6VE8](entries/6VE8-the-converter-is-a-plugin-of-freemocap.md) | The repository is a converter plugin of FreeMoCap for the DLC project of a user; it trains nothing and publishes no example; the folders and the pins | superseded by H18G |
| [KCS2](entries/KCS2-convert-the-project-of-a-user-and-train-nothing.md) | The repository converts the DLC project of a user, and trains nothing; the folders, the environments and the pins | superseded by RG8Q |
| [NBH8](entries/NBH8-conversion-from-three-project-files-to-two-onnx-files.md) | The conversion: three files of the project in; one fp32 and one fp16 file at batch 3 out; ResNet at opset 20, HRNet at opset 23 | superseded by 5MSJ |
| [RG8Q](entries/RG8Q-the-users-example-project-and-the-pins-of-the-import.md) | The repository converts the DLC project of a user, trains nothing and publishes no example; the folders, the environments and the pins | superseded by 6VE8 |
| [WYN4](entries/WYN4-scope-training-and-export-in-one-repository.md) | The repository trains and exports DLC models: single-animal ResNet and HRNet first, with raw heatmaps | superseded by KCS2 |
