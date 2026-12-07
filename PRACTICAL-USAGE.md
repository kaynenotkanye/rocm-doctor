# Practical usage after MVP-9

After [MVP-9](MVP-9.md), I want to use ROCm Doctor alongside regular work on the AMD GPU. My goals are to see how its checks hold up across real inference sessions and to learn what I can do with the applications themselves. These are personal usage goals outside the project roadmap. If you're setting up a similar environment, you can try the same exercises with models and prompts you care about.

## Run real inference

If you need the ROCm Doctor CLI, follow the [PyPI installation instructions](README.md#quick-start).

Start with a ROCm Doctor check for the backend you plan to use, then run the application directly. A passing deep check tells you that a short workload ran under the tested conditions. Longer sessions and different inputs give you a chance to see what happens in everyday use.

- **llama.cpp.** Run a local GGUF with a few short prompts, then try a longer prompt or a different context size. Check the application's output for GPU layer offload. [llama.cpp setup and checks](README.md#check-an-installed-llamacpp-build)
- **Ollama.** Run several conversations through the local service with a model you've already pulled. Try follow-up prompts and observe what happens when you switch between models. [Ollama setup and checks](MVP-8.md#repeatable-setup-and-validation)
- **vLLM.** Serve a local model and send a few requests to its OpenAI-compatible chat completions endpoint. Try a single prompt, then a follow-up request that includes the conversation history. [vLLM setup](MVP-9.md#standalone-install-and-verification)

## Capture gaps the checks might miss

If a workload fails after the doctor passes, or the doctor flags a setup that works, save the doctor's `--json` report and the application command and error. Record the model or quantization and the workload settings that mattered, such as context size or the number of simultaneous requests. Before sharing, remove secrets and private paths. A reproducible discrepancy can help clarify what the current check covers and whether a diagnostic change would help.

## Build a ComfyUI workflow

I also want to learn ComfyUI as a user and build image workflows I can reuse. Start with a basic text-to-image workflow and save it once it runs. Change one setting at a time, such as the seed or image size, and see how it affects the result. From there, try adapting the workflow for something you want to make, such as refining an existing image or upscaling a result.

These exercises can be done directly in ComfyUI. ROCm Doctor's ComfyUI environment checks are planned for [1.0.0](ROADMAP.md#100-release-requirements).
