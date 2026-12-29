# Source and licensing notes

This independent research snapshot includes project source, custom tensor layout descriptions, checksums and selected synthetic benchmark data. No open-source license has been selected for this project's original work. Publication alone does not specify redistribution terms.

The [Mistral model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) lists the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md). Obtain model files separately and review the applicable terms before use. No model weights, tokenizer files, checkpoint payloads or upstream runtime copies are distributed here.

The implementation was developed with reference to the [Mistral-maintained inference code](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3). Python packages, CUDA, OpenSSL, libibverbs and other dependencies remain subject to their own terms.

The R10 front end adapter in `r10/src/api/official` runs on Mistral's vLLM fork (Apache License 2.0), which its setup script downloads. The output-rule library in `r10/lib/llg_c_src` is a small interface to llguidance (MIT License), also downloaded when it is built.

This project is independent of the model publisher and hardware vendor.
