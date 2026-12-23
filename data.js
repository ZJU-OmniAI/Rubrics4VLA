const paper = {
  "title": "Rubrics4VLA: Shaping Safer and More Reliable VLA Trajectories with Evolving Rubrics",
  "authors": [
    "Qiuting Yu",
    "Miao Pan",
    "Jiarun Li",
    "Kaili Liu",
    "Sicheng He",
    "Tao Zhang",
    "Jintao Chen",
    "Yongliang Shen",
    "Jianwei Yin",
    "Yueting Zhuang",
    "Xuhong Zhang",
    "Wenqi Zhang"
  ],
  "affiliations": [
    "1 Zhejiang University",
    "2 Xidian University"
  ],
  "abstract": "Vision-Language-Action (VLA) models have demonstrated promising generalization across robotic manipulation tasks, yet their training and evaluation still rely heavily on a binary success signal: whether the task is completed. This signal provides only a coarse measure of execution quality in two respects. First, task execution entails physical requirements concerning safety, smooth motion, and stable interaction that are often left implicit in natural-language instructions. Second, as a training signal, binary success provides limited discrimination among trajectories: it cannot distinguish complete failures from near-complete attempts, or clean task completions from completions achieved by chance and accompanied by collisions. We therefore introduce Rubrics4VLA, a framework for multidimensional trajectory assessment and reward construction that is agnostic to the VLA policy architecture and reinforcement learning (RL) algorithm. Rubrics4VLA decomposes trajectory quality into five dimensions: success, task progress, safety, motion quality, and interaction quality. A vision-language model (VLM) generates structured, task-specific rubrics and uses them to identify predefined task-progress anchors and observable error items in execution videos, which are then aggregated into a scalar reward for RL. To keep the reward informative as the policy improves, Rubrics4VLA updates its training rubrics using recent error-item trigger statistics and newly observed failure patterns, removing error items that no longer occur and adding newly observed error items. For post-training evaluation, we compare policies using four metrics covering task success rate, target-distance improvement, mean collision count, and mean execution steps. Experiments on LIBERO, MetaWorld, and RoboTwin2.0 show that Rubrics4VLA maintains comparable success rates while reducing the number of collisions and improving execution efficiency.",
  "primary_category_suggestion": "cs.RO",
  "arxiv_id": null,
  "bib": "@unpublished{yu2026rubrics4vla,\n  title = {{Rubrics4VLA}: Shaping Safer and More Reliable {VLA} Trajectories with Evolving Rubrics},\n  author = {Yu, Qiuting and Pan, Miao and Li, Jiarun and Liu, Kaili and He, Sicheng and Zhang, Tao and Chen, Jintao and Shen, Yongliang and Yin, Jianwei and Zhuang, Yueting and Zhang, Xuhong and Zhang, Wenqi},\n  year = {2026},\n  note = {Preprint}\n}\n",
  "results": [
    [
      "LIBERO",
      "SFT",
      "58.2",
      "0.15",
      "3.16",
      "226.7",
      "1.25",
      "156.4"
    ],
    [
      "LIBERO",
      "Success-only RL",
      "94.1",
      "0.26",
      "1.60",
      "166.6",
      "1.17",
      "154.6"
    ],
    [
      "LIBERO",
      "Rubrics4VLA",
      "94.9",
      "0.30",
      "1.25",
      "156.4",
      "0.87",
      "145.4"
    ],
    [
      "MetaWorld",
      "SFT",
      "46.2",
      "0.09",
      "0.96",
      "142.5",
      "0.68",
      "75.5"
    ],
    [
      "MetaWorld",
      "Success-only RL",
      "71.2",
      "0.11",
      "0.99",
      "101.9",
      "0.73",
      "62.2"
    ],
    [
      "MetaWorld",
      "Rubrics4VLA",
      "75.0",
      "0.12",
      "0.82",
      "93.7",
      "0.53",
      "58.2"
    ],
    [
      "RoboTwin2.0",
      "SFT",
      "36.7",
      "-0.6",
      "4.6",
      "166.7",
      "1.7",
      "135.9"
    ],
    [
      "RoboTwin2.0",
      "Success-only RL",
      "72.4",
      "-0.1",
      "3.9",
      "138.6",
      "1.7",
      "119.9"
    ],
    [
      "RoboTwin2.0",
      "Rubrics4VLA",
      "84.4",
      "0.1",
      "2.5",
      "124.3",
      "0.9",
      "112.2"
    ]
  ],
  "real": [
    [
      "Success-only RL",
      "63.3",
      "1.10",
      "356.82"
    ],
    [
      "Rubrics4VLA",
      "75.0",
      "0.52",
      "298.20"
    ]
  ],
  "libero": [
    [
      "Spatial",
      "SFT",
      "62.5",
      "0.12",
      "2.64",
      "157.0",
      "1.50",
      "107.2"
    ],
    [
      "Spatial",
      "Success-only RL",
      "95.3",
      "0.24",
      "1.67",
      "109.1",
      "1.48",
      "102.6"
    ],
    [
      "Spatial",
      "Rubrics4VLA",
      "96.9",
      "0.27",
      "1.58",
      "101.0",
      "1.44",
      "96.6"
    ],
    [
      "Object",
      "SFT",
      "60.9",
      "0.19",
      "2.19",
      "186.1",
      "0.64",
      "151.5"
    ],
    [
      "Object",
      "Success-only RL",
      "100.0",
      "0.36",
      "0.66",
      "140.4",
      "0.66",
      "140.4"
    ],
    [
      "Object",
      "Rubrics4VLA",
      "100.0",
      "0.37",
      "0.30",
      "132.1",
      "0.30",
      "132.1"
    ],
    [
      "Goal",
      "SFT",
      "57.8",
      "0.09",
      "3.25",
      "199.5",
      "1.11",
      "111.5"
    ],
    [
      "Goal",
      "Success-only RL",
      "92.2",
      "0.16",
      "1.78",
      "131.4",
      "0.95",
      "115.4"
    ],
    [
      "Goal",
      "Rubrics4VLA",
      "95.3",
      "0.25",
      "1.38",
      "118.8",
      "0.84",
      "108.9"
    ],
    [
      "Long",
      "SFT",
      "51.6",
      "0.21",
      "4.55",
      "364.1",
      "1.73",
      "255.4"
    ],
    [
      "Long",
      "Success-only RL",
      "89.1",
      "0.28",
      "2.30",
      "285.4",
      "1.59",
      "259.9"
    ],
    [
      "Long",
      "Rubrics4VLA",
      "87.5",
      "0.29",
      "1.75",
      "273.5",
      "0.91",
      "244.0"
    ]
  ],
  "robotwin": [
    [
      "Place container on plate",
      "SFT",
      "53.1",
      "0.5",
      "132.6",
      "117.3"
    ],
    [
      "Place container on plate",
      "Success-only RL",
      "84.4",
      "0.5",
      "111.3",
      "104.2"
    ],
    [
      "Place container on plate",
      "Rubrics4VLA",
      "93.8",
      "0.4",
      "100.9",
      "97.6"
    ],
    [
      "Move can beside pot",
      "SFT",
      "10.2",
      "2.3",
      "194.8",
      "148.6"
    ],
    [
      "Move can beside pot",
      "Success-only RL",
      "72.7",
      "3.4",
      "149.5",
      "130.5"
    ],
    [
      "Move can beside pot",
      "Rubrics4VLA",
      "82.8",
      "1.3",
      "135.3",
      "121.8"
    ],
    [
      "Place empty cup",
      "SFT",
      "46.9",
      "2.3",
      "172.7",
      "141.8"
    ],
    [
      "Place empty cup",
      "Success-only RL",
      "60.2",
      "1.3",
      "154.9",
      "125.1"
    ],
    [
      "Place empty cup",
      "Rubrics4VLA",
      "76.6",
      "1.1",
      "136.7",
      "117.3"
    ]
  ]
};
