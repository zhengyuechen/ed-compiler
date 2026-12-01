Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# LSM partner gap of the 30-site kagome torus (2026-11-26, physics study)

Question: the lowest singlet has momentum $k_0$; how much higher is the lowest singlet at $k_0+Q$?
$$\delta_\pi=E_{\min}(S{=}0,k_0+Q)-E_{\min}(S{=}0),\qquad \Delta_t=E_{\min}(S{=}1)-E_{\min}(S{=}0).$$

## Geometry

Periods $T_1=(2,1)$, $T_2=(-2,4)$ (in units of the kagome Bravais vectors $a_1,a_2$, $\angle(a_1,a_2)=60^\circ$); 10 unit cells, 30 sites.
$|T_1|=\sqrt7=2.6458$, $|T_2|=\sqrt{12}=3.4641$, angle $70.9^\circ$. Translation group $\mathbb Z_{10}$; only $C_2$ is left of the point group (inversion; the little groups at $k=0$ and $(\pi,0)$ each have two one-dimensional representations X0, X1).
Momenta are written as $(k\cdot a_1,k\cdot a_2)/\pi$ (the `k_over_pi` printed by `edc_cli` is this quantity). The 10 allowed points satisfy $2\theta_1+\theta_2\in2\pi\mathbb Z$, $-2\theta_1+4\theta_2\in2\pi\mathbb Z$; the only order-two momentum is $Q=(1,0)$.

## Results

| Quantity | Value |
|---|---|
| $k_0$ | $\pm(0.6,\,0.8)$ (inversion pair, X0) |
| $E_{\min}(S{=}0)$ | $-13.15431894847017$ |
| $k_0+Q$ | $(1.6,\,0.8)\equiv-(0.4,\,1.2)$; not equal to $-k_0=(1.4,1.2)$ |
| $E_{\min}(S{=}0,k_0+Q)$ | $-13.149526478468426$ |
| $E_{\min}(S{=}1)$ | $-13.001463412047572$ ($k=0$, X0) |
| $\delta_\pi/J$ | $0.004792470002$ |
| $\Delta_t/J$ | $0.152855536423$ |
| $\delta_\pi/\Delta_t$ | $0.031353$ |

- **Representation at $k_0+Q$:** the inversion orbit of $(0.4,1.2)$ has only one block, X0 (multiplicity 2); the two flip blocks together (7757513 + 7754237 dimensions) make up the whole $S_z=0$ momentum sector ($\binom{30}{15}/10$), so there is no other point-group representation to merge.
- **Spin:** $N/2=15$ is odd, so in $S_z=0$ the spin-flip eigenvalue of a singlet is $-1$. Three checks:
  - every flip=−1 level below the lowest value of the full Sz=1 spectrum ($-13.00146$) is absent from Sz=1, so all of them are $S=0$.
  - Direct measurement of $S(Q{=}0)=S(S+1)/N$: $1.0\times10^{-12}$ at $k_0$, $6.8\times10^{-13}$ at $k_0+Q$ (singlets); $0.0666667=2/30$ for the triplet ($S=1$).
  - The triplet $-13.00146341$ is also the lowest level in Sz=0, flip=+1.
- **Residuals and independent starts:**
  - `rule=bound` error estimates: $4.7\times10^{-19}$ for $E_0$, $6.2\times10^{-16}$ for $E(k_0+Q)$, $1.0\times10^{-15}$ for $E_1$.
  - With $k_0+Q$ given as $(1.6,0.8)$ and as $(0.4,1.2)$, the energies are bit-identical.
  - Independent engine `engine=k` (CPU, no spin flip, whole momentum sector): $-13.154318948420$ at $k_0$, $-13.149526478425$ at $k_0+Q$, $-13.001463411993$ for the triplet; differs from the `sub` engine by $\le5\times10^{-11}$.

## Comparison with other tori

| Torus | Periods | Shape | $k_0$ | Partner momentum | $\delta_\pi/J$ | $\Delta_t/J$ | $\delta_\pi/\Delta_t$ | Source |
|---|---|---|---|---|---|---|---|---|
| 18b (same torus as 2×3) | (2,−2),(−2,−1) | 2.000×2.646, 100.9°, $C_2$ | $(1,0)$ | $\Gamma$ | 0.0399580307 | 0.2845671776 | 0.140417 | certification line `t18b_Sz0/1.jsonl`, recomputed here |
| 24 (different from 24c) | (1,2),(−3,2) | 2.646×2.646, 98.2° | $\Gamma$ | $(0,1)$ | 0.0690480869 | 0.2078287421 | 0.332236 | certification line `t24_Sz0/1.jsonl`, recomputed here |
| **30** | (2,1),(−2,4) | 2.646×3.464, 70.9°, $C_2$ | $\pm(0.6,0.8)$ | $(1.6,0.8)$ | **0.0047924700** | **0.1528555364** | **0.031353** | this directory |
| 36c (same torus as 4×3) | (3,0),(−1,4) | 3.000×3.606, 73.9° | — | — | — | — | 0.064130 | A12–A13 handover (absolute energies not recomputed here) |

All momenta are $(k\cdot a_1,k\cdot a_2)/\pi$. The $k_0$ of 18b and 24 are symmetry points; the $k_0$ of the 30-site torus is not. All four tori have different shapes, so the ratios cannot simply be ordered by size.

## Reproduction

Code: ed-compiler main `ceb74fc`, unpacked on the cluster at `edc/kagome_gap/code/edc_ceb74fc`.
Inputs, outputs and job scripts are in `raw/`; the the cluster originals are in `edc/kagome_gap/out/lsm30/`.

| Job | Content | Device | Time |
|---|---|---|---|
| 4718055 | `t30_Sz0`, `t30_Sz1` (two lowest levels per block); `t24_Sz0_repro` | H100 | 17.7 s, 17.8 s |
| 4718060 | `b_*` (rule=bound error bounds), `m_*` ($S(Q{=}0)$) | H100 | 3–10 s each |
| 4718059, 4718062 | `i_*` (`engine=k`, independent check) | CPU 16 cores | 18–33 s |

(4718058 failed because rule=bound and measure were used together; it was split and resubmitted.)

```bash
python edc_cli.py raw/t30_Sz0.edc > t30_Sz0.jsonl
```
