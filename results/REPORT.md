# Classical 1D1V Vlasov–Poisson Solver: Verification & Benchmark Report

- **Test Suite (`tests.json`):** PASS (`51` tests, `0` failures, `0` errors)
- **Solver Configuration:** `ClassicalVPSolver` (`mp7` + `rkn4`, 4-point Gauss–Legendre FV initialization, `rfft` Poisson, `float64`)

## 1. Linear & Kinetic Physics Benchmarks (`physics.json`)

| Benchmark | Theory $(\omega_r, \gamma)$ | Measured $(\omega_r, \gamma)$ | Rel. $\gamma$ Err | Rel. $\omega_r$ Err | Pass |
| --- | --- | --- | ---: | ---: | --- |
| Landau $k=0.2$ | $(1.0639843, -5.5107415\times 10^{-5})$ | $(1.0639915, -5.5169635\times 10^{-5})$ | `1.129e-3` | `6.716e-6` | True |
| Landau $k=0.3$ | $(1.1598465, -1.2620368\times 10^{-2})$ | $(1.1598669, -1.2624227\times 10^{-2})$ | `3.058e-4` | `1.757e-5` | True |
| Landau $k=0.4$ | $(1.2850570, -6.6127959\times 10^{-2})$ | $(1.2850833, -6.6143153\times 10^{-2})$ | `2.298e-4` | `2.052e-5` | True |
| Landau $k=0.5$ | $(1.4156619, -1.5335947\times 10^{-1})$ | $(1.4156955, -1.5338533\times 10^{-1})$ | `1.687e-4` | `2.372e-5` | True |
| Two-Stream ($k=0.3$) | $(0.0, 0.3199906)$ | $(0.0, 0.3199721)$ | `5.772e-5` | — | True |
| Bump-on-Tail ($k=0.3$) | $(1.0012179, 0.1980980)$ | $(1.0013805, 0.1977879)$ | `1.565e-3` | `1.624e-4` | True |

- **Bump-on-Tail Penrose Cutoff:** `k_c = 0.483152`
- **Ampère vs. Poisson Consistency (Nonlinear Landau $T=10$):** `max RMS(E_Poisson - E_Ampere) = 2.058e-4`
- **Spatial Plasma Echo ($m_1=1, m_2=3, \tau=8.0, t_{\mathrm{echo,th}}=12.0$):** Peak in $m=2$ at $t=13.150$ ($22.6\times$ prominence), invariant across $N_v=1024$ ($T_R=268.1$) and $N_v=2048$ ($T_R=536.2$).
- **BGK Vortex Coalescence ($m=2$ primary + $m=1$ subharmonic):** Primary saturation at $t=18.65$ ($|\widehat{E}_2|=0.3832$), subharmonic crossover at $t=30.85$, peak $|\widehat{E}_1|=0.2933$.

## 2. Independent 4-Factor Convergence (`256 x 2048`, `mp7 + rkn4`)

### Nonlinear Landau ($T=40$, $\alpha=0.5, k=0.5$)
| Refinement | Complex Mode Diff | Field RMS Diff | Dist. $D_0$ | Dist. $D_g$ |
| --- | ---: | ---: | ---: | ---: |
| `domain` ($v_{\max}=11.25$) | `7.212e-9` | `3.291e-8` | `1.804e-5` | `1.345e-5` |
| `space` ($512\times 2048$) | `2.413e-5` | `2.816e-5` | `7.092e-3` | `5.286e-3` |
| `time` ($\Delta t=0.025$) | `5.814e-5` | `6.269e-5` | `5.684e-3` | `4.238e-3` |
| `velocity` ($256\times 4096$) | `5.611e-5` | `8.188e-5` | `4.586e-2` | `3.442e-2` |

### Two-Stream Saturation ($T=60$, $\alpha=10^{-3}, k=0.3$)
| Refinement | Complex Mode Diff | Field RMS Diff | Dist. $D_0$ | Dist. $D_g$ |
| --- | ---: | ---: | ---: | ---: |
| `domain` ($v_{\max}=11.25$) | `1.741e-5` | `3.940e-5` | `1.099e+0` | `7.825e-4` |
| `space` ($512\times 2048$) | `1.412e-2` | `2.031e-2` | `2.419e+2` | `2.046e-1` |
| `time` ($\Delta t=0.025$) | `1.599e-3` | `2.731e-3` | `2.153e+1` | `1.940e-2` |
| `velocity` ($256\times 4096$) | `2.650e-4` | `4.168e-4` | `7.096e+0` | `1.183e-2` |
