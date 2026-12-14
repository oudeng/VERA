# fit/transform adjudication (reviewer R1-3)

| method | separable | mechanism | what is fitted | what is transformed |
|---|---|---|---|---|
| MeanMode | **YES** | closed-form column statistic | per-column observed mean (continuous) and mode (categorical) | missing cells of the new frame are filled with the stored constants; nothing is recomputed |
| KNN | **YES** | instance-based; donor pool + distance normalisation | continuous ranges for the Gower denominator, and the imputed training fold retained as the donor pool | each new row is scored against the fixed donor pool; new rows are never donors for one another |
| MICE | **YES** | chained equations; imputation sequence replay | label encoders, initial fill values, and for every (iteration, column) either the posterior mean beta_hat with its Cholesky factor, residual scale, training predicted means and donor values (PMM branch) or the fitted logistic model | the stored sequence is replayed in order on the new frame; no regression is refitted |
| MissForest | **YES** | iterative random forests; imputation sequence replay | category codes, initial fill values, and the random forest fitted at each (iteration, column) up to the gamma stopping point | the stored forests predict on the new frame in the same order; no forest is refitted |
| GAIN | **NO** | adversarial single-table training | - | - |
| MIWAE | **NO** | importance-weighted VAE, single-table training | - | - |
| HyperImpute | **NO** | AutoML column-model search; package exposes a fit/transform facade that does not separate | - | - |
| TabCSDI | **NO** | conditional score-based diffusion, single-table training | - | - |

## Why the negatives cannot be separated

### GAIN

Three blockers, in decreasing order of how fundamental they are. (i) Objective: the discriminator is
trained to recover the mask of the table it is fitted on, and the hint mechanism
(GAIN_v5.py:262-272) samples that same mask; the generator's adversarial term is therefore defined
relative to one table's missingness pattern, so applying it to a fold with a different pattern is
out-of-distribution by construction. (ii) State: the generator and discriminator are constructed
inside impute() (GAIN_v5.py:395-396) and the min-max normaliser is fitted there too (:374); nothing
survives the call, and there is no inference entry point. (iii) Encoding: the one-hot width is
derived from the vocabulary of the frame being imputed (:212-216), so a level present only in the
test fold has no slot. Blockers (ii) and (iii) are engineering; (i) is methodological. We do not add
a transform path because doing so would replace the published GAIN protocol with one of our own
invention, which is exactly the criticism we are trying to answer.

### MIWAE

MIWAE's encoder/decoder are amortised, so a transform path is conceivable, but it does not exist in
the reference implementation and cannot be added without redefining the method: the encoder and
decoder are constructed inside impute() (MIWAE_v3.py:397-409), the continuous normaliser is fitted
inside _prepare_data, the one-hot vocabulary is read off the frame under imputation, and the
imputation step is a self-normalised importance-weighted average over L=10000 draws taken during the
same call. Carrying state would mean persisting the encoder, the decoder, the normaliser and the
vocabulary, and writing a new inference routine -- i.e. shipping a variant of MIWAE rather than
MIWAE.

### HyperImpute

Separable in principle -- HyperImpute is an iterative per-column regression, structurally the same
shape as MICE and MissForest, both of which we did separate. It is not separable in the reference
package. hyperimpute's HyperImputePlugin advertises the sklearn estimator API (it inherits
sklearn.impute._base._BaseImputer), but plugin_hyperimpute.py:124-125 defines _fit as `return self`
-- it stores nothing -- and :127-128 defines _transform as `self.model.fit_transform(X)`, which
reruns the whole AutoML search on the frame passed to transform. We verified this empirically: after
p.fit(train), p.transform(test) is elementwise identical to a fresh plugin's fit_transform(test), so
the training fold has no influence at all. Implementing genuine separation would mean re-
implementing the column-model search, which is HyperImpute's entire contribution; we would then no
longer be benchmarking HyperImpute. This is a defect of the published package, not of our harness,
and we report it as such.

### TabCSDI

The denoiser is conditioned on the observed entries of the table it was trained on: _encode(...,
fit=True) is called from impute() (TabCSDI_v1.py:597) and fixes the standardisation constants, the
label set and the encoded width in the same call that trains the model and runs the reverse
diffusion. No fitted object outlives impute(), and the reverse process is executed over the training
matrix's mask. As with MIWAE, a transform path would be new code rather than the published method.

## Fallback protocol for the non-separable methods

Fold-independent imputation. The training fold and the test fold are each imputed by a separate
instance of the method, fitted only on its own fold. No parameter, statistic, donor or gradient
crosses the fold boundary, so the test fold's imputed values are a function of the test fold's
observed cells alone. This is weaker than fit/transform -- it does not reproduce the deployment
situation in which a fixed imputer meets one new record -- and we say so explicitly rather than
presenting it as equivalent.
