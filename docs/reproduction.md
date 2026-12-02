# Comparing CaP-Bench with the paper

[Appendix K.3 of the paper](https://arxiv.org/html/2603.22435v2#A11.SS3) identifies
Gemini-3-Pro as the visual differencing model (VDM) in the main paper. The current
CLI default is the provider key `google/gemini-3.1-pro-preview`. Check the
provider's exact model identity before labeling an evaluation as a reproduction.

Use the same explicit VDM model and endpoint across all coding models in a
controlled comparison. In the CLI, `--model` and `--server-url` select the coder.
`--visual-differencing-model` and `--visual-differencing-model-server-url`
select the VDM independently. The VDM model string must appear in
`VLM_MODELS`. In the CLI's trial runner, the VDM shares the coder's
`--temperature`, `--max-tokens` and `--reasoning-effort` arguments. The provider
decides which options it implements.

Record exact model IDs and revisions, provider or inference engine, effective
sampling and output budgets, image preprocessing, task seeds and repository
commit. Report alternate VDM backbones as separate experimental conditions.
The released code does not establish the paper's exact Qwen backend settings,
quantization, sampling, context length, or thinking budget. Keep those values
marked as unpublished when comparing against the paper, and record CaP-RL
training and evaluation settings separately.

See [Issue #28](https://github.com/capgym/cap-x/issues/28) and the
[configuration guide](configuration.md).
