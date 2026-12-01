# Burau representation, Squier's form, and non-Abelian anyons

Reproducible calculations for [arXiv:2510.18186](https://arxiv.org/abs/2510.18186).

The [Physica Scripta submission package](submissions/PHYSSCR-157170/README.md)
contains the revised manuscript and letters, editable LaTeX sources, and the
verified files prepared for journal upload.

The code reproduces the manuscript's constructive unitary representation of
the braid group $B_3$. The positive Squier form gives a common similarity
from the specialized Burau generators to ordinary $2\times2$ unitary gates.
Each gate is then reconstructed as
$e^{i\eta}R_z(a)R_y(b)R_z(c)$.

The scripts verify:

- the exact Squier identities and the two intervals of definiteness;
- Euclidean unitarity of the Burau generators after sign normalization of
  the Squier form;
- the Yang--Baxter relation and noncommutativity of the $B_3$ generators;
- Euler reconstruction throughout the phase grid, with separate tests of
  diagonal and antidiagonal gates and phases near the domain boundaries;
- the matrix trace witness for the products $U_1U_2$ and $U_2U_1$, its closed
  form, and its maxima at $\omega=\pi/3,5\pi/3$; and
- the examples at seventh roots, including their Squier signatures, generator
  orders, and commutator traces.

Writing $K=(U_1U_2)^\dagger(U_2U_1)$, the witness is
$\mathcal W_{\rm NA}=\tfrac12\sqrt{1-|\operatorname{tr}K|^2/4}$.
Its strict positivity inside the definiteness region, together with the
braid relation, establishes the constructed non-Abelian braid action.
The construction concerns ordinary unitary gates; it does not establish
anyonic quasiparticles or topological protection.

Using Python 3.11 or newer, run everything from a clean environment with:

    python -m pip install -r requirements.txt
    python reproduce.py

The single reproduction command writes:

- pics_burau/witness_gap_summary.png
- results/verification.json

The root `pics_burau` link points to the manuscript's figure directory in
`submissions/PHYSSCR-157170/source/`. The reproducer and manuscript share
one stored image.

burau_switch.py contains the reusable numerical implementation, while
symbolic_checks.py verifies the defining algebraic identities exactly.
The numerical diagnostics include the phase grid size, valid and excluded
sample counts, endpoint margin, and residuals. The witness is computed from
the traceless part of the instantiated relative matrix, independently of
its closed form: for a unitary $2\times2$ matrix $K$ it equals
$\|K-\tfrac12(\operatorname{tr}K)I\|_F/(2\sqrt2)$.
The trace definition and this norm formula are checked against one another
at every valid phase. The controlled order unitary
$\operatorname{diag}(U_1U_2,U_2U_1)$ is also checked directly.
Euler angles are chosen pointwise; they need not vary
continuously across coordinate boundaries. The positive form and closed
form witness reject phases outside the same open definiteness region.

## Independent follow-on programs

The [device research studies](programs/README.md) are kept
separate from this manuscript and from its reproduction command. Each track
has its own assumptions, code, figures, and results. The associated classical
device blueprint, digital twin, and compiler benchmark are engineering
artifacts, not additions to the paper.
