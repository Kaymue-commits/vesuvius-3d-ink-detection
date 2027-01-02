# Third-party notices

| Component | Source | License | Evidence |
|---|---|---|---|
| reader-v3 checkpoint | https://huggingface.co/domenicor046/reader-v3 | MIT | model card metadata "license: mit"; README "MIT licence" |
| reader-v4 checkpoint | https://huggingface.co/domenicor046/reader-v4 | MIT | model card metadata "license: mit"; README "Code and checkpoint: MIT" |
| surface_m7_nnunet checkpoint | https://huggingface.co/scrollprize/surface_m7_nnunet | Apache-2.0 as declared by the uploader | model card metadata "license: apache-2.0"; the card adds that if the original authors (Kaggle Surface Detection 1st place) specify different terms, those govern |
| villa / koine_machines code (dependency, not bundled) | https://github.com/ScrollPrize/villa, commit 47a9c37f6f8e99afdab47bb46ad425aa726f5dc0 | MIT | LICENSE file in the repository: "MIT License, Copyright (c) 2024 Vesuvius Challenge" |
| inference/vendor/pretrained_common.py, run_step3_curved.py | our project code built on villa | same as our code | |

Checkpoint sha256 values were compared with the LFS object ids on the Hugging Face file listings and match.

## m7 original-authors caveat

Hugging Face (uploaded as scrollprize/surface_m7_nnunet) lists surface_m7_nnunet under Apache-2.0, but the model card says the terms of the original authors govern if they differ. Those authors are the first-place team of the Kaggle Vesuvius Challenge - Surface Detection competition. We have not separately verified any terms they may have published. The Apache-2.0 license of our own code does not change the license of this checkpoint.

Our own code is licensed under Apache-2.0; see LICENSE.
