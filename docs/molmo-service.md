# Local Molmo2 point prompting

Some CaP-X APIs use Molmo2 for image point prompts. Their default client expects
`allenai/Molmo2-8B` at `http://127.0.0.1:8122/v1`. Start this service separately
from the simulator and its other perception services.

```bash
uv venv .venv-molmo --python 3.12
uv pip install --python .venv-molmo/bin/python 'vllm==0.15.0'
.venv-molmo/bin/vllm serve allenai/Molmo2-8B --host 127.0.0.1 --port 8122
```

From a second terminal, verify that the server advertises the model ID:

```bash
curl -fsS http://127.0.0.1:8122/v1/models
```

A successful model-list response confirms discovery. An image point-prompt test
is still needed to verify inference. The
[Ai2 model card](https://huggingface.co/allenai/Molmo2-8B#deploy) shows the
OpenAI-compatible request format.

For Cube Stack experiments without this service, the reduced-API NoMolmo
configurations omit the Molmo tool from the prompt and the executor.
