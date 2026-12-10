# DNOF
This repository contains the Python implementation of **DNOF** from the paper:

"DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning" (AAAI 2027) ([arXiv:2612.14618](https://arxiv.org/abs/2612.14618))

## Abstract
Deep tabular models often struggle in high-dimensional, low-sample-size (HDLSS) settings, where a proliferation of features and limited samples induce unstable learning and poor generalization. Existing neural trees rely on random subspace assignment for inter-tree diversity, and deep tabular learning methods are ineffective at harnessing high-dimensional information. Critically, neither paradigm produces diversity among base learners that depends on the input. To address these challenges, we propose the Diverse Neural Oblique Forest (DNOF). It equips each tree with an independent feature gating network, producing tree-specific diverse feature subspaces that enable effective learning in high-dimensional spaces. A Unified Oblique Decision Network is then employed to build an ensemble of oblique trees with shared parameters, allowing expressive non-axis-aligned decision boundaries to be learned. The final prediction is obtained through adaptive aggregation of tree outputs. We provide a generalization error bound that reveals how gating controls model capacity. Extensive experiments on multiple HDLSS datasets demonstrate that DNOF achieves superior predictive performance compared to state-of-the-art methods, while also being memory-efficient and providing insight into feature utilization.

![DNOF framework](./images/DNOF_framework.png)

# Requirements
The Python environment and versions of dependency packages used in this implementation are as follows:
```
Python==3.8.18
torch==2.4.0
pytorch-lightning==2.4.0
scikit-learn==1.3.2
numpy==1.24.3
scipy==1.10.1
```

# Usage
We provide a demo in the test.py file, using the sample dataset warpAR10P stored in data/warpAR10P.mat.
```
python test.py
```

# Cite This Repository
If you use this code in your research, please cite both the original paper and this code repository:

Paper Citation (BibTeX):
```
@misc{lin2026dnofdiverseneuraloblique,
      title={DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning}, 
      author={Zhikai Lin and Zhaohong Huang and Yong Xu and Yong Chen and Kunhong Liu},
      year={2026},
      eprint={2612.14618},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.14618}, 
}
```

Code Repository
```
@software{DNOF_Code,
  author = {Zhikai Lin},
  title = {DNOF},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/MLDMXM2017/DNOF}}
}
```
