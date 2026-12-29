# What the checks establish

A reversible codec can return identical checkpoint bytes and still produce different generated text across runs. Weight restoration, numerical agreement and task success each need their own check.

## Count each case once

The initial result was **151/156** on three in-house synthetic suites across R05 builds. The first 60 text cases ran with drafting both off and on. Both configurations passed the same 59 cases. The total counts those cases once. Six image checks passed. A separate set of 90 tasks passed 86, including 16 of 20 programming tasks.

![First attempts in the three suites, with five truncated attempts marked in orange](../figures/checks.svg)

The five failures ended at output limits. With larger budgets, all five passed on a separate attempt. One used 242 tokens, another used 3,212, and three required 7,019, 12,547 and 7,789. Two completions fit within their original limits. The original instruction case had a 1,024-token cap. A later short retest used 512. It was not a matched repeat. Longer budgets help some cases, but run-to-run variation also matters.

These suites are correlated. Twenty extended cases used one cost formula with changed values and documents. A high pass rate on them cannot establish parity with the upstream model. The six verified paired tasks all passed in three configurations. We excluded an earlier 30-task comparison as evidence of true two-way execution because it included serial fallbacks and missing counters.

## Test the grader too

A first report scorer accepted two swapped regional costs since it only checked whether values appeared somewhere. The revised scorer binds costs to rows and checks the budget verdict. All three report variants passed. It rejected a row swap, a contradictory verdict and missing citations in three negative controls. Citation presence does not verify every cited claim. The repair suite passed core checks in all three runs. Two included fully working regression tests.

## Numerical repeatability

A single 29-token diagnostic compared the automatic path with a separate CPU implementation reading checkpoint tensors. The final top prediction agreed, yet the relative L2 difference of the logits was about 6.90% and 17 expert-routing differences were recorded. Changing precision within the CPU reference itself gave about 5.83% relative L2 difference. A custom CPU implementation is a cross-check, not an upstream reference.

In two overlapping single-request runs with the same nominal settings, output length changed in 29 of 30 cases. A smaller three-repeat experiment at zero temperature found three distinct sequences for the code and math cases under both automatic and canonical expert paths. Only the canonical short logic case repeated exactly three times. Equal lengths can hide different token sequences.

The next experiment should freeze the binary, tokenizer, prompt IDs and cache state, compare identical forced prefixes and locate the first diverging operation. The current measurements do not identify a unique cause.

## What can be audited

The [case ledger](../../results/r05/capability.csv) and [verification summary](../../results/r05/verification.json) support recounting and checking budgets and overlap. We omit prompts, completions, token sequences, tools' arguments and raw traces. Regrading the historical answers requires material outside this package. The [CPU sampler test](../../bench/test_full_sampler.py) is independently runnable and covers probability distributions on six generated vectors. It does not validate the whole speculative loop.
