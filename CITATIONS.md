# Citations / 引用

本项目包含以下论文算法的平台实现或移植，以及功能示例所用公开数据集的引用。
若在研究或衍生工作中使用相关能力或数据，请按学术惯例引用对应论文。
引用不改变代码许可；代码与权重许可见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## CIF（少样本异常检测后端）

```bibtex
@article{lin2025commonality,
  title={Commonality in Few: Few-Shot Multimodal Anomaly Detection via Hypergraph-Enhanced Memory},
  author={Lin, Yuxuan and Yan, Hanjing and Tong, Xuan and Chang, Yang and Wang, Huanzhen and Zhou, Ziheng and Gao, Shuyong and Wang, Yan and Zhang, Wenqiang},
  journal={arXiv preprint arXiv:2511.05966},
  year={2025}
}
```

上游：<https://github.com/Sunny5250/CIF>（MIT）

## SubspaceAD（少样本异常检测后端）

```bibtex
@inproceedings{lendering2026subspacead,
  title={SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling},
  author={Lendering, Camile and Akdag, Erkut and Bondarev, Egor},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={28557--28566},
  year={2026}
}
```

上游：<https://github.com/CLendering/SubspaceAD>（Apache-2.0）

## DINO（CIF 特征底座）

```bibtex
@inproceedings{caron2021emerging,
  title={Emerging Properties in Self-Supervised Vision Transformers},
  author={Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J{\'e}gou, Herv{\'e} and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2021}
}
```

上游：<https://github.com/facebookresearch/dino>（Apache-2.0）

## DINOv2（SubspaceAD 特征底座）

```bibtex
@article{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and others},
  journal={arXiv preprint arXiv:2304.07193},
  year={2023}
}

@article{darcet2023vision,
  title={Vision Transformers Need Registers},
  author={Darcet, Timoth{\'e}e and Oquab, Maxime and Mairal, Julien and Bojanowski, Piotr},
  journal={arXiv preprint arXiv:2309.16588},
  year={2023}
}
```

上游：<https://github.com/facebookresearch/dinov2>（Apache-2.0）

## PatchCore（无监督异常检测基线）

```bibtex
@inproceedings{roth2022towards,
  title={Towards Total Recall in Industrial Anomaly Detection},
  author={Roth, Karsten and Pemula, Latha and Zepeda, Joaquin and Sch{\"o}lkopf, Bernhard and Brox, Thomas and Gehler, Peter},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}
```

## KolektorSDD（功能示例数据集）

```bibtex
@article{Tabernik2019JIM,
  author = {Tabernik, Domen and {\v{S}}ela, Samo and Skvar{\v{c}}, Jure and Sko{\v{c}}aj, Danijel},
  journal = {Journal of Intelligent Manufacturing},
  title = {{Segmentation-Based Deep-Learning Approach for Surface-Defect Detection}},
  year = {2019},
  month = {May},
  day = {15},
  doi = {10.1007/s10845-019-01476-x}
}
```

来源：<https://www.vicos.si/Downloads/KolektorSDD>。许可 CC BY-NC-SA 4.0，
仅限非商业用途；商业使用请联系发布方。
