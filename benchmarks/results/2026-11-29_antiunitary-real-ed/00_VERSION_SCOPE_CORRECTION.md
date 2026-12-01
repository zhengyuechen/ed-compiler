Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/00_VERSION_SCOPE_CORRECTION.md (copied 2026-11-30; the original is not maintained here)

# Correction of version provenance and scope of conclusions

Date: 2026-11-29. This document supplements and narrows the original REPORT.md in this directory with respect to its account of "capabilities newly added to the repository" and of competing implementations. The original experimental data still correspond to a clearly pinned public baseline; they do not constitute a comparison against a different production repository.

## 1. Where exactly this round's working copy came from

The public remote used in this round is:

https://github.com/zhengyuechen/ed-compiler.git

Workspace path:

~~~text
/workspace/scratch/376a106c50e4/ed-compiler
~~~

After receiving the production repository's feedback, git ls-remote was run again and gave:

~~~text
dfb0d385a0c43285d2b82273e05339fa4558dbed  refs/heads/main
55bd1a6c86a950c4a21c807cb8f16932bb4c12ca refs/heads/research/joint-execution-planning
~~~

These two commits really exist in the specified public repository; they are not a main-line identity made up for this round. This round's implementation commit 76b16fe8a13f7246544aceb89e64ea78c8d74cb3 and evidence commit ed5c5b3fefcd60c470e48a3460917cff22501877 exist only on a local research branch; they were not pushed, so another worktree cannot be expected to have them automatically.

A full-tree search of the pinned dfb0d385 finds no real_form or su2ed; the signature of its edc_glayout.LayoutEngine has no real_form, and the real/complex decision is self.real = M <= 2. This source-code finding holds within the audited snapshot.

But this fact does not imply that the user's local/the cluster production repository lacks the corresponding capability. Earlier project records already distinguish the local research version from the public release version; the recorded local path was <local> Drive/(internal) This round neither mounted nor re-checked that Mac path directly, nor obtained the full Git graph of the production repository, so it makes no judgement about the common ancestor of the two histories, how one was rebuilt, or whether they form a fork in the usual sense.

## 2. Production-side feedback and its evidential status

The production-side report forwarded by the user states:

- its LayoutEngine has had the antiunitary real form with real_form=True since 11-23;
- its su2ed already has the corresponding all-momentum real representation and total-spin blocking;
- in four complex-momentum sectors of the 18-site breathing kagome, the old coupling-sum check wrongly allowed an inversion that does not preserve the model, giving wrong energies;
- integration-branch commit 8bc587b has strengthened the per-bond, per-group-element check, and the the cluster regression is in progress.

These are production-side feedback; this round did not obtain the content of that commit, nor independently rerun its breathing numbers or the cluster regression. 8bc587b cannot be resolved in this round's local object store, which only shows that this working copy lacks the object, not that it does not exist elsewhere or on any remote.

## 3. Interpretations that must be corrected

1. Narrow the stated contribution to: implementing the known antiunitary real coordinates and single-row fusion on the on-demand SubEngine path of the public dfb0d385 snapshot. It can no longer be summarised as the user's whole production compiler gaining a global ED real form for the first time.
2. Narrow the performance table to: a CPU comparison, within the same public snapshot, between the original on-demand, stored and complex LayoutEngine paths and the new on-demand real path. It does not cover the production real LayoutEngine or su2ed and is not sufficient to judge the best strategy for the production repository.
3. If the production LayoutEngine already uses the same mathematics, it should be listed as the closest internal precedent. edc_rows in the public snapshot also already has a global real-matrix path for the special ring-of-rows / mirror-parity case; "only the DMRG layer has used realification before" is likewise too broad.
4. The original patch applies only to its specified baseline. Differing pyproject and entry files mean it must be ported against the target source; the production repository must not be overwritten with files from another public version.
5. Do not merge this round's prototype as a whole. Port first the independent counterexample/regression tests and the small fix for the CLI to forward the existing rtol explicitly. Keep the on-demand real SubEngine path as a research prototype; consider integrating it only when there is real demand from non-SU(2), storage-limited tasks, and after a matched comparison against the fastest applicable engine in the production repository.

## 4. Valid conclusions from the counterexample and acceptance boundaries

This round's counterexample correctly identifies two independent conditions:

\[
\chi(PgP^{-1})=\overline{\chi(g)},\qquad
P H^*P^{-1}=H.
\]

The former does not guarantee the latter. For a real Hamiltonian, the second equation reduces to verifying term by term that P preserves the model. Comparing only coupling sums misses symmetry breaking where positions differ but the sums are equal.

A candidate P need not belong to the unitary little group of the current k. For example, inversion can send k to -k, and complex conjugation then returns it to the original sector. Therefore:

- if point_ops is only a restriction to a subgroup of the chosen unitary sector, searching the normalizer outside it is not by itself a mathematical error;
- if the parameter also carries a user meaning of "do not use these operations", the interface must also respect that meaning;
- in any case, every finally selected P must pass the model-invariance, character-compatibility and square checks;
- the breathing model breaking C2 does not automatically mean no other valid antiunitary real structure exists; one cannot force all candidates to fail, only exclude invalid ones.

For the production fix, the regression should independently check random Hv, Hermiticity, full small-block spectra/low spectra and true residuals on a genuine translation-only sector, and test inputs where invariance is broken only by a change of positions while the coupling sums stay equal. Positive cases on the uniform model should also be kept; "it now rejects breathing" cannot alone serve as the full acceptance.

For past production jobs whose actual Hamiltonian does preserve the chosen P, the premise of this particular defect does not hold. This round did not check those job inputs one by one, so it does not additionally sign off a no-impact conclusion for the whole batch of historical production results.

## 5. Precise limits on the scope of SU(2) usage

If the production su2ed already supports the target model and sector, this round has no evidence that the new SubEngine prototype should be used instead.

For N spin-1/2 sites with N even, the total M=0 and S=0 dimensions without spatial symmetry satisfy

\[
d_{S=0}={N\choose N/2}-{N\choose N/2+1}
       =\frac{{N\choose N/2}}{N/2+1}.
\]

So N/2+1 is the exact overall ratio here and should not automatically be taken as the exact ratio for each momentum block. Per momentum one should use

\[
d_{S=0}(k)=d_{M=0}(k)-d_{M=1}(k).
\]

A uniform longitudinal Zeeman field also does not automatically break total-spin blocking: for an SU(2)-symmetric H0,

\[
[S^2,H_0-hS^z_{\rm tot}]=0,
\]

and a fixed M block is only shifted in energy. Better targets for evaluating this prototype are XXZ, inhomogeneous fields that genuinely mix total spin, or other models lacking a usable total-spin reduction, rather than a generic "add an external field".

## 6. Rules for authoritative sources going forward

The following development rules are recommended, and this session will distinguish names accordingly from now on:

- authoritative development repository: the production/research repository the user actually maintains and accepts on the cluster;
- the cluster: a deployment checkout of that repository pinned to a full SHA, not a second independent development main line;
- public GitHub: a selected and tested release outlet; a main of the same name alone does not mean it covers all production functionality;
- this workspace: a research checkout on a pinned public snapshot, not a replacement for the production main;
- at the start of every task record the repo root, remote, full HEAD, dirty diff, the actual paths of the modules called and key source hashes; align on these identities before judging capability gaps and performance.

The production fix 8bc587b remains subject to the established regression and integration process of the repository it lives in. This round does not automatically synchronise the two histories, and does not overwrite or publish production research content.
