# ReVLA license scope and third-party notices

The [MIT License](LICENSE) covers the original ReVLA software, including the analysis and plotting code under `paper/`. The same grant applies to the five standalone correctors listed in the [published manifest](https://huggingface.co/NijiTasogare123/ReVLA/blob/9fc60e4b40db0d5aa97daf8ee48edc1951c2dd94/manifest.json): Spatial, Object, Goal, LIBERO-10 and Mug. The weights are separate downloads, not part of the Python wheel.

The paper, manuscript text, figures (including `assets/`) and experimental data (including `paper/*.csv`) are outside this MIT grant. No additional rights in those materials are granted here. This does not restrict rights otherwise available under applicable law.

## External components

ReVLA calls external libraries through their APIs. They are installed separately and remain under their respective licenses. The links below identify important upstream terms; consult the versions you actually use.

| Component | Upstream notice or terms |
| --- | --- |
| OpenVLA-OFT code | [MIT](https://github.com/moojink/openvla-oft/blob/main/LICENSE), copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang. |
| LIBERO code | [MIT](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/LICENSE), copyright (c) 2023 Lifelong Robot Learning |
| OpenVLA code and policy lineage | [OpenVLA licensing notes](https://github.com/openvla/openvla#readme) distinguish the MIT code from model-specific obligations. |
| Numerical and serialization libraries | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [SafeTensors](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| Optional model integrations | [OFT Transformers fork](https://github.com/moojink/transformers-openvla-oft), [PEFT](https://github.com/huggingface/peft/blob/main/LICENSE) |

The ReVLA grant does not cover underlying models, adapters, simulation assets, datasets or third-party outputs. In particular, review the applicable base model terms, including the [Llama 2 Community License](https://github.com/meta-llama/llama/blob/llama_v2/LICENSE) where relevant, before using or redistributing a combined system. Preserve any upstream notices required for components you redistribute.
