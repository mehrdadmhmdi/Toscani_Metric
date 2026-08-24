# Interactive Visualization

`fourier-embedding.html` is a self-contained interactive essay (no dependencies, no build step — open it in any browser) accompanying the paper.

- **Part I — the classical foundation.** The characteristic-function map Φ: 𝒫(ℝ) → C_b(ℝ; ℂ) as a faithful embedding: the winding/barycenter picture of φ_μ(ξ), the measure–fingerprint dictionary, Lévy's uniqueness theorem run live as a numerical decoder (blur → invert → sharpen), Bochner's description of the image, Lévy continuity and escaping mass, Heyde's equal-moments log-normal family, and the sup-form Toscani metric d_s = T_{s,∞} with its moment-matching finiteness phenomenon.
- **Part II — the paper.** Live demos of the paper's results: the finiteness window d/p < s < 1 + d/p and its sharpness (Propositions 6 and 9), the global Wasserstein control and the dilation-scaling obstruction to any global reverse (Theorem 22, Lemma 23), and a numerical verification of the Hilbert-case identity T²_{s,2} = c(d,H)·MMD²_{k_H} with the energy kernel (Lemma 39, Corollary 40).

All curves are computed in-browser from the formulas shown; nothing is prerendered.
