# References and upstream materials

- **Molmo2**. Ai2's upstream model, processor, and architecture.
  [Official source](https://github.com/allenai/molmo2) ·
  [Molmo2-4B model card](https://huggingface.co/allenai/Molmo2-4B) ·
  [Technical report](https://allenai.org/papers/molmo2).
- **Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning**.
  Research reference for answer-sensitive visual token importance and
  gradient–activation supervision. [Paper](https://arxiv.org/abs/2612.29796).
  This release implements the project's Molmo2-specific V4J ranking and
  physical pruning pipeline.
- **TextVQA**. Singh et al., *Towards VQA Models That Can Read*, CVPR 2019.
  [Paper](https://arxiv.org/abs/1904.08920) · [Dataset](https://textvqa.org/dataset/).
  Dataset images and annotations are obtained from the dataset provider.
- **MMF / Pythia**. The TextVQA answer normalization in this repository
  follows the EvalAIAnswerProcessor lineage.
  [MMF](https://github.com/facebookresearch/mmf) ·
  [Upstream license](https://github.com/facebookresearch/mmf/blob/main/LICENSE) ·
  [Bundled license](../licenses/MMF-BSD-3-Clause.txt).
