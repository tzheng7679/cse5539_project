# Speculative Decoding with Hybrid Models

This is the codebase for my speculative decoding implementation and stuff I use to make RecurrentGemma usable for SD.

In [/runners](./runners), I have the scripts that I ran to benchmark my models. These are pretty much just wrappers around stuff in [specdec](specdec).

[/specdec](specdec) is where I put my core speculative decoding loop

- [hybrid_cache.py](specdec/hybrid_cache.py) contains my implementation for RecurrentGemma's state cache
- [qualitative.py](specdec/qualitative.py) contains the loop I used to run on the qualitative SPEED-Bench split for all models
- [throughput.py](specdec/throughput.py) contains the loop I used to run on the throughput SPEED-Bench split for all models
- [recurrentgemma_patch.py](specdec/recurrentgemma_patch.py) contains a patch that I use on RecurrentGemma so that I can pass multiple tokens without overriding RecurrentGemma's state. Passing multiple tokens to RecurrentGemma after the first pass completely wipes the model's state, so I change the implementation so that it doesn't wipe.
- [shaped.py](specdec/shared.py) contains methods that I share between the qualitative and throughput runs. This is stuff for making forward passes cleanly, checking how many tokens to accept/reject/pass, etc... stuff that would be used across SD implementations. The qualitative and throughput methods are defined separately since I collect different metrics with each.

[/stats](stats) is a mess of Jupyter notebooks that I used to create the tables in the report. There are no annotations, so good luck trying to figure out what the code does (I did not name variables well)

[/tests](tests) is some old code I kept from when I was testing my speculative decoding loop. None of them apply to the implementation that I have now, but they're still there for posterity.

[/doc](doc) Is where I keep my LaTeX stuff.

## Dependencies/Installations

I do package management with `uv`. It should be pretty easy to set up: running `uv sync` should work if you already have `uv`.

This also uses SPEED-Bench, which is surprisingly more difficult to download than you would think. The instructions I followed are at [https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench), where the main thing to see is using the `prepare_data.py` script, with:

> python3 prepare_data.py --dataset speed --config all
