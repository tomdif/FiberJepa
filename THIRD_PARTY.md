# Acknowledgments and third-party materials

Fiber-JEPA is an independent research project by Thomas DiFiore. It uses public research environments and compares against other teams' systems. The project's [MIT license](LICENSE) and [research materials notice](NOTICE) cover the original Fiber-JEPA contributions. The named projects retain their own terms. No affiliation, review or endorsement by any reference author is implied.

## References and data sources

| Source | Use in this project | Terms and citation |
| --- | --- | --- |
| [LeWorldModel](https://github.com/lucas-maes/le-wm) | Task configurations, image-control benchmarks and pretrained comparisons | [MIT](https://github.com/lucas-maes/le-wm/blob/main/LICENSE). Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun and Randall Balestriero, [LeWorldModel](https://arxiv.org/abs/2603.19312), 2026. Obtain [data and weights](https://huggingface.co/quentinll) from their source and check individual cards. |
| [H-JEPA](https://github.com/kevinghst/H-JEPA) | Long-horizon evaluation interfaces, recorded tasks, offline motion metrics and reference models | [MIT software](https://github.com/kevinghst/H-JEPA/blob/main/LICENSE), [model card](https://huggingface.co/jepa-world-models/h-jepa), [CC BY 4.0 dataset](https://huggingface.co/datasets/jepa-world-models/h-jepa). Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun and Randall Balestriero, [H-JEPA](https://arxiv.org/abs/2610.06805), 2026. |
| [DROID](https://droid-dataset.github.io/) | Offline demonstrations of robot manipulation | Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis and colleagues, [DROID](https://arxiv.org/abs/2403.12945), RSS 2024. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the changes below. |
| [INTACT](https://github.com/zju3dv/INTACT-JEPA) | Direct policy comparison with released E1 weights | [MIT](https://github.com/zju3dv/INTACT-JEPA/blob/main/LICENSE), [provenance](https://github.com/zju3dv/INTACT-JEPA/blob/main/NOTICE.md), [paper](https://arxiv.org/abs/2607.26056). |
| [Stable WorldModel](https://github.com/galilai-group/stable-worldmodel) | Simulator and native scoring interfaces | See the upstream package and its individual dependencies. The H-JEPA experiments use the fork in H-JEPA. |
| [JEPA Dojo](https://github.com/halcdev/jepa-dojo) | Push-T Pro play generator, rendering, isolated grading and replay | [MIT](https://github.com/halcdev/jepa-dojo/blob/main/LICENSE). Haddy Alchaer, [Push-T Pro](https://github.com/halcdev/jepa-dojo/tree/24f06e93ef572a6c72ff5e7ee66b9609aec57e1b/jepa_dojo/pusht_pro). |
| [OGBench](https://github.com/seohongpark/ogbench) | Simulated cube manipulation, offline play and evaluation tasks | [MIT code](https://github.com/seohongpark/ogbench/blob/master/LICENSE). Seohong Park and colleagues, [OGBench](https://arxiv.org/abs/2410.20092). |
| [JEPA4R](https://github.com/AIGeeksGroup/JEPA4R) | Multi-object reset, camera and observation conventions | [Apache 2.0 code](https://github.com/AIGeeksGroup/JEPA4R/blob/main/LICENSE), [paper](https://arxiv.org/abs/2611.19771). |
| [CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM) | Matched manifests and stricter task definitions | [MIT](https://github.com/DavidSunok/CLEAR-LeWM/blob/main/LICENSE), [protocol](https://github.com/DavidSunok/CLEAR-LeWM/blob/18275b66b26899ea451ecdfacf4710a7c3062e5c/docs/V1_EVALUATION.md). |
| [Fast-JEPA](https://github.com/DeepCybo-PhysAI/Fast-JEPA) and [Short Hops](https://github.com/TalOved1/Short_Hops_WM) | Evaluation cases and training exclusions for longer plans | [Fast-JEPA MIT](https://github.com/DeepCybo-PhysAI/Fast-JEPA/blob/main/LICENSE) and [Short Hops MIT](https://github.com/TalOved1/Short_Hops_WM/blob/main/LICENSE). |

The DROID 1.0.1 material used here comes from [the H-JEPA distribution](https://huggingface.co/datasets/jepa-world-models/h-jepa#droid). Its authors supply a selected, re-encoded 256-pixel training corpus, extracted trajectory arrays and 16 raw evaluation clips. Fiber-JEPA samples endpoint images and intermediate training frames, resizes images, constructs 5 Hz action differences, creates separate episode splits and computes path metrics. DROID remains under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The same credit and license apply to DROID-derived trajectory data. The model download does not include videos.

The [source registry](configs/sources.json) identifies the pinned revisions. The [related-work guide](docs/related-work.md) distinguishes the terms on papers, software and model files. Baseline repositories, raw data, reference weights and simulator installations are obtained separately.

## Software notices

For completeness, the [upstream notices](licenses/README.md) preserve the source notices of research projects used by the adapters. They apply to their respective projects and any retained portions of their code. This repository does not distribute full copies of those projects.
