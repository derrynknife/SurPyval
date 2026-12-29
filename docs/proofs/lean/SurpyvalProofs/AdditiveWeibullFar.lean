import SurpyvalProofs.AdditiveWeibullData

/-!
# Ceilings far out in the shape

**Theorems 3, 8, 9, 12 and 13** of `docs/proofs/additive_weibull.rst`: what the log-likelihood is at most for every shape from `S` on, for a Weibull, and for a Gompertz
that rises or falls. They are proven with late entry; without it they are Theorems 3, 8 and 9.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullFar

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ}

/-- A balance: numbers above 0 with which the covariates of the units `B` add up to 0. -/
structure Balance (D : WatchData ι p) (B : Finset ι) (w : ι → ℝ) : Prop where
  pos : ∀ i ∈ B, 0 < w i
  zero : ∑ i ∈ B, w i • D.z i = 0

variable (D : WatchData ι p)

/-- `θ i`: a half for a unit in the balance `B`, 1 for another. (It is asked of the failures that are not in `J`.) -/
noncomputable def theta (B : Finset ι) (i : ι) : ℝ := if i ∈ B then 1 / 2 else 1

/-- `n' i`: half the weight of a failure in `B` that is not in `J`, and the weight of any other unit in `B`. -/
noncomputable def half (B J : Finset ι) (i : ι) : ℝ := if i ∈ D.failed \ J then D.n i / 2 else D.n i

/-- `min n' Δ / w` over the balance. -/
noncomputable def least (B J : Finset ι) (w : ι → ℝ) (hB : B.Nonempty) : ℝ := B.inf' hB fun i => half D B J i * D.time i / w i

/-- `N`: the weight of the failures. -/
def weightF : ℝ := ∑ i ∈ D.failed, D.n i

/-! ### One unit, and one balance -/

variable {D} {Bs : Base} {β : Fin p → ℝ}

/-- Along a balance the coefficients cancel. -/
lemma balance_cancel {B : Finset ι} {w : ι → ℝ} (h : Balance D B w) (β : Fin p → ℝ) : ∑ i ∈ B, w i * (β ⬝ᵥ D.z i) = 0 := by
  have := congrArg (fun v => β ⬝ᵥ v) h.zero
  simpa [dotProduct_sum, dotProduct_smul] using this

/-- (a): the hazard of a failure in a balance is at most what the baseline's are of all of it. -/
lemma haz_le {B : Finset ι} {v : ι → ℝ} (h : Balance D B v) (hs : D.InSupport Bs β) {f : ι} (hf : f ∈ B) :
    D.haz Bs β f ≤ ∑ i ∈ B, v i / v f * Bs.haz (D.x i) := by
  have v0 := h.pos f hf
  have e : ∑ i ∈ B, v i * D.haz Bs β i = ∑ i ∈ B, v i * Bs.haz (D.x i) := by
    simp only [WatchData.haz, mul_add, Finset.sum_add_distrib, balance_cancel h β, add_zero]
  have le : v f * D.haz Bs β f ≤ ∑ i ∈ B, v i * D.haz Bs β i :=
    Finset.single_le_sum (f := fun i => v i * D.haz Bs β i) (fun i hi => mul_nonneg (h.pos i hi).le (hs i).1) hf
  rw [e] at le
  have : ∑ i ∈ B, v i / v f * Bs.haz (D.x i) = (∑ i ∈ B, v i * Bs.haz (D.x i)) / v f := by
    rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [this, le_div_iff₀ v0, mul_comm]; exact le

/-- The number that (b) comes to. -/
lemma log_sub_le {y b U : ℝ} (hy : 0 < y) (hby : b ≤ y) (hU : 0 < U) (hbU : b ≤ U) : log y - y + b ≤ max 0 (log U) := by
  rcases le_or_gt b 1 with h | h
  · exact le_max_of_le_left (by linarith [log_le_sub_one_of_pos hy])
  · have b0 : 0 < b := by linarith
    refine le_max_of_le_right ?_
    have h1 := log_le_sub_one_of_pos (div_pos hy b0)
    rw [log_div hy.ne' b0.ne'] at h1
    have h2 : y / b - 1 ≤ y - b := by rw [div_sub_one b0.ne', div_le_iff₀ b0]; nlinarith
    linarith [log_le_log b0 hbU]

/-- (b): the log of a failure's hazard, less the part `θ` of what its time costs. -/
lemma failure_le (hD : D.Legal) {i : ι} (hG : 0 ≤ D.loss Bs β i) (hh : 0 < D.haz Bs β i) {θ U : ℝ} (hθ : 0 < θ) (hU : 0 < U)
    (hc : θ * D.time i * D.shift Bs i ≤ U) : log (D.haz Bs β i) - θ * D.loss Bs β i ≤ -log (θ * D.time i) + max 0 (log U) := by
  have t := hD.time_pos i
  have e := WatchData.loss_eq (B := Bs) hD β i
  have k : 0 < θ * D.time i := mul_pos hθ t
  have hs : D.shift Bs i ≤ D.haz Bs β i := by
    rw [e] at hG; linarith [nonneg_of_mul_nonneg_right hG t]
  have := log_sub_le (mul_pos k hh) (mul_le_mul_of_nonneg_left hs k.le) hU hc
  rw [log_mul k.ne' hh.ne'] at this
  rw [e]; nlinarith

/-- (c): what the units of a balance lose. -/
lemma balance_loss (hD : D.Legal) (hG : ∀ i, 0 ≤ D.loss Bs β i) {B J : Finset ι} {w : ι → ℝ} (h : Balance D B w) (hB : B.Nonempty) :
    least D B J w hB * ∑ i ∈ B, w i / D.time i * (Bs.cum (D.x i) - Bs.cum (D.e i)) ≤ ∑ i ∈ B, half D B J i * D.loss Bs β i := by
  have e : ∑ i ∈ B, w i / D.time i * (Bs.cum (D.x i) - Bs.cum (D.e i)) = ∑ i ∈ B, w i / D.time i * D.loss Bs β i := by
    have : ∀ i ∈ B, w i / D.time i * D.loss Bs β i = w i / D.time i * (Bs.cum (D.x i) - Bs.cum (D.e i)) + w i * (β ⬝ᵥ D.z i) := fun i _ => by
      have := (hD.time_pos i).ne'
      rw [WatchData.loss]; field_simp
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, balance_cancel h β, add_zero]
  rw [e, Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have w0 := h.pos i hi
  have t0 := hD.time_pos i
  have l : least D B J w hB ≤ half D B J i * D.time i / w i := Finset.inf'_le _ hi
  rw [← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (hG i)
  calc _ ≤ half D B J i * D.time i / w i * (w i / D.time i) := mul_le_mul_of_nonneg_right l (by positivity)
    _ = half D B J i := by field_simp

lemma half_pos (hD : D.Legal) (B J : Finset ι) (i : ι) : 0 < half D B J i := by
  rw [half]; split_ifs
  · linarith [hD.n_pos i]
  · exact hD.n_pos i

lemma least_pos (hD : D.Legal) {B J : Finset ι} {w : ι → ℝ} (h : Balance D B w) (hB : B.Nonempty) : 0 < least D B J w hB := by
  rw [least, Finset.lt_inf'_iff]
  exact fun i hi => div_pos (mul_pos (half_pos hD B J i) (hD.time_pos i)) (h.pos i hi)

/-- **The three parts together.** `a f u` is at least the hazard of a failure in `J`, `u` at least what (b) asks of the others, and `K` at most what (c) gives. -/
lemma parts (hD : D.Legal) (hf : D.Finite Bs β) (hG : ∀ i, 0 ≤ D.loss Bs β i) {B J : Finset ι} (hJ : J ⊆ D.failed) {a : ι → ℝ} {u U K : ℝ} (hu : 0 < u)
    (hU : 0 < U) (ha : ∀ f ∈ J, 0 < a f ∧ D.haz Bs β f ≤ a f * u) (hb : ∀ i ∈ D.failed \ J, theta B i * D.time i * D.shift Bs i ≤ U)
    (hc : K ≤ ∑ i ∈ B, half D B J i * D.loss Bs β i) :
    D.logLik Bs β ≤ ∑ f ∈ J, D.n f * log (a f) - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      ((∑ f ∈ J, D.n f) * log u + (∑ i ∈ D.failed \ J, D.n i) * max 0 (log U)) - K := by
  have θ0 : ∀ i, 0 < theta B i := fun i => by rw [theta]; split_ifs <;> norm_num
  -- the losses, shared out
  have share : ∑ i ∈ D.failed \ J, D.n i * (theta B i * D.loss Bs β i) + ∑ i ∈ B, half D B J i * D.loss Bs β i ≤ ∑ i, D.n i * D.loss Bs β i := by
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => i ∈ D.failed \ J ∨ i ∈ B)]
    have e1 : ∑ i ∈ D.failed \ J, D.n i * (theta B i * D.loss Bs β i) = ∑ i, if i ∈ D.failed \ J then D.n i * (theta B i * D.loss Bs β i) else 0 := by
      rw [Finset.sum_ite_mem, Finset.univ_inter]
    have e2 : ∑ i ∈ B, half D B J i * D.loss Bs β i = ∑ i, if i ∈ B then half D B J i * D.loss Bs β i else 0 := by
      rw [Finset.sum_ite_mem, Finset.univ_inter]
    rw [Finset.sum_filter_add_sum_filter_not, e1, e2, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have n0 := mul_nonneg (hD.n_pos i).le (hG i)
    by_cases h1 : i ∈ D.failed \ J <;> by_cases h2 : i ∈ B
    · rw [if_pos h1, if_pos h2, theta, half, if_pos h2, if_pos h1]; apply le_of_eq; ring
    · rw [if_pos h1, if_neg h2, theta, if_neg h2]; apply le_of_eq; ring
    · rw [if_neg h1, if_pos h2, half, if_neg h1]; apply le_of_eq; ring
    · rw [if_neg h1, if_neg h2]; linarith
  have h1 : ∑ f ∈ J, D.n f * log (D.haz Bs β f) ≤ ∑ f ∈ J, D.n f * log (a f) + (∑ f ∈ J, D.n f) * log u := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun f hf' => ?_
    obtain ⟨a0, a1⟩ := ha f hf'
    have := log_le_log (hf.2 f (hJ hf')) a1
    rw [log_mul a0.ne' hu.ne'] at this
    nlinarith [hD.n_pos f]
  have h2 : ∑ i ∈ D.failed \ J, D.n i * log (D.haz Bs β i) ≤ ∑ i ∈ D.failed \ J, D.n i * (theta B i * D.loss Bs β i) -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) + (∑ i ∈ D.failed \ J, D.n i) * max 0 (log U) := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i hi => ?_
    have := failure_le hD (hG i) (hf.2 i (Finset.mem_sdiff.1 hi).1) (θ0 i) hU (hb i hi)
    nlinarith [hD.n_pos i]
  rw [WatchData.logLik, ← Finset.sum_sdiff hJ]
  linarith

/-- What is left is highest at the first shape `S`: `u ≤ s q T` with the weight `N₁ + N₂` on its log, against `κ T` and `R s`. -/
lemma finish {N₁ N₂ R S s q T κ u : ℝ} (h1 : 0 ≤ N₁) (h2 : 0 ≤ N₂) (hN : 0 < N₁ + N₂) (hS : 0 < S) (hs : S ≤ s) (hR : N₁ + N₂ ≤ S * R) (hq : 0 < q) (hT : 0 < T)
    (hκ : 0 < κ) (hu : 0 < u) (hu' : u ≤ s * q * T) :
    N₁ * log u + N₂ * max 0 (log u) - κ * T - R * s ≤ -(R * S) + max 0 ((N₁ + N₂) * log (S * q * (N₁ + N₂) / κ) - (N₁ + N₂)) := by
  set N := N₁ + N₂ with hNdef
  have s0 : 0 < s := hS.trans_le hs
  have R0 : 0 < R := by
    by_contra h; push Not at h; nlinarith
  rcases le_or_gt u 1 with h | h
  · have l : log u ≤ 0 := log_nonpos hu.le h
    rw [max_eq_left l]
    have : N₁ * log u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h1 l
    have := le_max_left (0 : ℝ) (N * log (S * q * N / κ) - N)
    nlinarith [mul_pos hκ hT, mul_le_mul_of_nonneg_left hs R0.le]
  · have l : 0 < log u := log_pos h
    rw [max_eq_right l.le]
    have e : N₁ * log u + N₂ * log u = N * log u := by rw [hNdef]; ring
    rw [e]
    have a1 : log u ≤ log (s * q * T) := log_le_log hu hu'
    -- `log (κ T / N) ≤ κ T / N - 1` and `log (s / S) ≤ s / S - 1`
    have a2 := log_le_sub_one_of_pos (show 0 < κ * T / N by positivity)
    have a3 := log_le_sub_one_of_pos (show 0 < s / S by positivity)
    have a4 : log (s * q * T) = log (s / S) + log (κ * T / N) + log (S * q * N / κ) := by
      rw [← log_mul (by positivity) (by positivity), ← log_mul (by positivity) (by positivity)]; congr 1; field_simp
    have a5 : N * (κ * T / N - 1) = κ * T - N := by field_simp
    have a6 : N * (s / S - 1) ≤ R * (s - S) := by
      have : N * (s / S - 1) = N / S * (s - S) := by field_simp
      rw [this]
      exact mul_le_mul_of_nonneg_right ((div_le_iff₀ hS).2 (by linarith)) (by linarith)
    have := le_max_right (0 : ℝ) (N * log (S * q * N / κ) - N)
    have b1 := mul_le_mul_of_nonneg_left a1 hN.le
    have b2 := mul_le_mul_of_nonneg_left a2 hN.le
    have b3 := mul_le_mul_of_nonneg_left a3 hN.le
    rw [a4] at b1
    nlinarith

/-! ### Rising far up -/

/-- The setting of the rising ends: `k` is in the balance `B` and is seen no earlier than the last failure; `J` are failures, not none, each in a balance whose units were all
seen before `x k`. -/
structure Late (D : WatchData ι p) (B : Finset ι) (w : ι → ℝ) (k : ι) (J : Finset ι) (Bf : ι → Finset ι) (v : ι → ι → ℝ) : Prop where
  bal : Balance D B w
  mem : k ∈ B
  last : ∀ f ∈ D.failed, D.x f ≤ D.x k
  sub : J ⊆ D.failed
  some : J.Nonempty
  balf : ∀ f ∈ J, Balance D (Bf f) (v f)
  memf : ∀ f ∈ J, f ∈ Bf f
  early : ∀ f ∈ J, ∀ i ∈ Bf f, D.x i < D.x k

section rising

variable {B : Finset ι} {w : ι → ℝ} {k : ι} {J : Finset ι} {Bf : ι → Finset ι} {v : ι → ι → ℝ}

open Classical in
/-- The last age in the balance of `f`. -/
noncomputable def lastAge (D : WatchData ι p) (Bf : ι → Finset ι) (f : ι) : ℝ := if h : (Bf f).Nonempty then (Bf f).sup' h D.x else 0

lemma lastAge_spec (h : Late D B w k J Bf v) (hD : D.Legal) {f : ι} (hf : f ∈ J) :
    0 < lastAge D Bf f ∧ lastAge D Bf f < D.x k ∧ ∀ i ∈ Bf f, D.x i ≤ lastAge D Bf f := by
  have ne : (Bf f).Nonempty := ⟨f, h.memf f hf⟩
  rw [lastAge, dif_pos ne]
  refine ⟨(hD.x_pos f).trans_le (Finset.le_sup' D.x (h.memf f hf)), (Finset.sup'_lt_iff ne).2 (h.early f hf), fun i hi => Finset.le_sup' D.x hi⟩

lemma theta_time_le (hD : D.Legal) (B : Finset ι) (i : ι) : 0 < theta B i * D.time i ∧ theta B i * D.time i ≤ D.x i := by
  have t := hD.time_pos i
  have l := hD.time_le i
  rw [theta]; split_ifs
  · constructor <;> linarith
  · constructor <;> linarith

/-- `A f = ∑ v i / (v f x i)` over the balance of `f`. -/
noncomputable def sumA (D : WatchData ι p) (Bf : ι → Finset ι) (v : ι → ι → ℝ) (f : ι) : ℝ := ∑ i ∈ Bf f, v f i / (v f f * D.x i)

/-- `V f = ∑ v i / v f`. -/
noncomputable def sumV (Bf : ι → Finset ι) (v : ι → ι → ℝ) (f : ι) : ℝ := ∑ i ∈ Bf f, v f i / v f f

lemma sumA_pos (h : Late D B w k J Bf v) (hD : D.Legal) {f : ι} (hf : f ∈ J) : 0 < sumA D Bf v f :=
  Finset.sum_pos (fun i hi => div_pos ((h.balf f hf).pos i hi) (mul_pos ((h.balf f hf).pos f (h.memf f hf)) (hD.x_pos i))) ⟨f, h.memf f hf⟩

lemma sumV_pos {J : Finset ι} (hb : ∀ f ∈ J, Balance D (Bf f) (v f)) (hm : ∀ f ∈ J, f ∈ Bf f) {f : ι} (hf : f ∈ J) : 0 < sumV Bf v f :=
  Finset.sum_pos (fun i hi => div_pos ((hb f hf).pos i hi) ((hb f hf).pos f (hm f hf))) ⟨f, hm f hf⟩

/-- `κ`, with the part `φ` of the cumulative hazard at `x k` that `k` was watched through. -/
noncomputable def kappa (D : WatchData ι p) (B J : Finset ι) (w : ι → ℝ) (k : ι) (hB : B.Nonempty) (φ : ℝ) : ℝ := w k / D.time k * least D B J w hB * φ

lemma kappa_pos (h : Late D B w k J Bf v) (hD : D.Legal) {φ : ℝ} (hφ : 0 < φ) : 0 < kappa D B J w k ⟨k, h.mem⟩ φ :=
  mul_pos (mul_pos (div_pos (h.bal.pos k h.mem) (hD.time_pos k)) (least_pos hD h.bal _)) hφ

/-- (c) for a baseline of which `k` was watched through the part `φ`. -/
lemma kappa_loss (h : Late D B w k J Bf v) (hD : D.Legal) (hB : Good Bs) (hG : ∀ i, 0 ≤ D.loss Bs β i) {φ : ℝ}
    (hφ : φ * Bs.cum (D.x k) ≤ Bs.cum (D.x k) - Bs.cum (D.e k)) :
    kappa D B J w k ⟨k, h.mem⟩ φ * Bs.cum (D.x k) ≤ ∑ i ∈ B, half D B J i * D.loss Bs β i := by
  refine le_trans ?_ (balance_loss hD hG h.bal ⟨k, h.mem⟩)
  have t := hD.time_pos k
  have wk := h.bal.pos k h.mem
  have one : w k / D.time k * (Bs.cum (D.x k) - Bs.cum (D.e k)) ≤ ∑ i ∈ B, w i / D.time i * (Bs.cum (D.x i) - Bs.cum (D.e i)) :=
    Finset.single_le_sum (f := fun i => w i / D.time i * (Bs.cum (D.x i) - Bs.cum (D.e i))) (fun i hi =>
      mul_nonneg (div_pos (h.bal.pos i hi) (hD.time_pos i)).le (sub_pos.2 (hB.cum_lt (hD.e_nonneg i) (hD.e_lt i))).le) h.mem
  have l := least_pos (J := J) hD h.bal ⟨k, h.mem⟩
  unfold kappa
  calc _ = least D B J w ⟨k, h.mem⟩ * (w k / D.time k * (φ * Bs.cum (D.x k))) := by ring
    _ ≤ least D B J w ⟨k, h.mem⟩ * (w k / D.time k * (Bs.cum (D.x k) - Bs.cum (D.e k))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hφ (by positivity)) l.le
    _ ≤ _ := mul_le_mul_of_nonneg_left one l.le

lemma weight_split (h : Late D B w k J Bf v) : (∑ f ∈ J, D.n f) + ∑ i ∈ D.failed \ J, D.n i = weightF D := by
  rw [weightF, ← Finset.sum_sdiff h.sub, add_comm]

/-- The ceiling of a rising baseline, from what its hazard is before `x k`. -/
lemma rising_ceiling (h : Late D B w k J Bf v) (hD : D.Legal) (hB : Good Bs) (hr : Rises Bs) (hf : D.Finite Bs β) {a ϱ : ι → ℝ} {S s q φ u : ℝ} (hS : 0 < S) (hs : S ≤ s)
    (hR : weightF D ≤ S * ∑ f ∈ J, D.n f * ϱ f) (hq : 0 < q) (hφ0 : 0 < φ) (hu : 0 < u) (hu' : u ≤ s * q * Bs.cum (D.x k)) (ha0 : ∀ f ∈ J, 0 < a f)
    (ha : ∀ f ∈ J, D.haz Bs β f ≤ a f * exp (-(s * ϱ f)) * u) (hb : ∀ i ∈ D.failed \ J, theta B i * D.time i * Bs.haz (D.x i) ≤ u)
    (hφ : φ * Bs.cum (D.x k) ≤ Bs.cum (D.x k) - Bs.cum (D.e k)) :
    D.logLik Bs β ≤ ∑ f ∈ J, D.n f * log (a f) - (∑ f ∈ J, D.n f * ϱ f) * S - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      max 0 (weightF D * log (S * q * weightF D / kappa D B J w k ⟨k, h.mem⟩ φ) - weightF D) := by
  have hG : ∀ i, 0 ≤ D.loss Bs β i := fun i => ((WatchData.additive_loss_nonneg hD hB hf.1 i).2.1 hr).1
  have T0 := hB.cum_pos (hD.x_pos k)
  have P := parts hD hf hG (B := B) h.sub hu hu (fun f hf' => ⟨mul_pos (ha0 f hf') (exp_pos _), ha f hf'⟩) (fun i hi => by
    refine le_trans ?_ (hb i hi)
    exact mul_le_mul_of_nonneg_left (WatchData.shift_rise hD hB hr i).2 (theta_time_le hD B i).1.le) (kappa_loss h hD hB hG hφ)
  have e : ∑ f ∈ J, D.n f * log (a f * exp (-(s * ϱ f))) = ∑ f ∈ J, D.n f * log (a f) - (∑ f ∈ J, D.n f * ϱ f) * s := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun f hf' => by rw [log_mul (ha0 f hf').ne' (exp_ne_zero _), log_exp]; ring
  rw [e] at P
  have ws := weight_split h
  have N1 : 0 ≤ ∑ f ∈ J, D.n f := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
  have N2 : 0 ≤ ∑ i ∈ D.failed \ J, D.n i := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
  have N0 : 0 < weightF D := Finset.sum_pos (fun i _ => hD.n_pos i) hD.some_failed
  have Q := finish N1 N2 (ws ▸ N0) hS hs (ws.symm ▸ hR) hq T0 (kappa_pos h hD hφ0) hu hu'
  rw [ws] at Q
  linarith

/-- **Theorem 12** of additive_weibull.rst, for a Weibull. With `k` seen last and `J` early, no member with a shape from `S ≥ max(1, N / R)` on, whatever its scale and
coefficients, is above the ceiling of Theorem 3, with `log (θ Δ)` in the place of `log (θ x)` and `1 - (e k / x k) ^ S` in `κ`. -/
theorem weibull_far_up (h : Late D B w k J Bf v) (hD : D.Legal) {xb s t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS1 : 1 ≤ S) (hs : S ≤ s)
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) (hf : D.Finite (weib xb s t) β) :
    D.logLik (weib xb s t) β ≤ ∑ f ∈ J, D.n f * log (sumA D Bf v f) - (∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      max 0 (weightF D * log (S * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - (D.e k / D.x k) ^ S)) - weightF D) := by
  have s0 : 0 < s := by linarith
  have hB := weib_good hxb s0 ht
  have xk := hD.x_pos k
  set T := (weib xb s t).cum (D.x k) with hT
  have T0 : 0 < T := hB.cum_pos xk
  have ek : 0 ≤ D.e k / D.x k ∧ D.e k / D.x k < 1 := ⟨div_nonneg (hD.e_nonneg k) xk.le, (div_lt_one xk).2 (hD.e_lt k)⟩
  -- the cumulative hazard and the hazard against `T`
  have cu : ∀ x, 0 ≤ x → (weib xb s t).cum x = T * (x / D.x k) ^ s := fun x hx => by
    simp only [hT, weib]
    rw [mul_assoc, ← mul_rpow (by positivity) (by positivity)]
    congr 2; field_simp
  have ha : ∀ x, 0 < x → (weib xb s t).haz x = s * T * ((x / D.x k) ^ s / x) := fun x hx => by
    have := cu x hx.le
    simp only [weib] at this ⊢
    calc _ = s * (t * (x / xb) ^ s) / x := by ring
      _ = _ := by rw [this]; ring
  have key := rising_ceiling h hD hB (weib_rises hxb (by linarith) ht) hf (a := sumA D Bf v) (ϱ := fun f => log (D.x k / lastAge D Bf f)) (S := S) (s := s) (q := 1)
    (φ := 1 - (D.e k / D.x k) ^ S) (u := s * T) (by linarith) hs hSR one_pos (sub_pos.2 (rpow_lt_one ek.1 ek.2 (by linarith))) (by positivity)
    (by rw [mul_one]) (fun f hf' => sumA_pos h hD hf') ?_ ?_ ?_
  · simpa only [mul_one] using key
  · intro f hf'
    obtain ⟨l0, l1, l2⟩ := lastAge_spec h hD hf'
    refine (haz_le (h.balf f hf') hf.1 (h.memf f hf')).trans ?_
    rw [sumA, Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => ?_
    have v0 := (h.balf f hf').pos i hi
    have vf := (h.balf f hf').pos f (h.memf f hf')
    have xi := hD.x_pos i
    have pw : (D.x i / D.x k) ^ s ≤ exp (-(s * log (D.x k / lastAge D Bf f))) := by
      have e : exp (-(s * log (D.x k / lastAge D Bf f))) = (lastAge D Bf f / D.x k) ^ s := by
        rw [rpow_def_of_pos (div_pos l0 xk), log_div xk.ne' l0.ne', log_div l0.ne' xk.ne']; congr 1; ring
      rw [e]
      exact rpow_le_rpow (by positivity) (div_le_div_of_nonneg_right (l2 i hi) xk.le) s0.le
    rw [ha _ xi]
    calc v f i / v f f * (s * T * ((D.x i / D.x k) ^ s / D.x i)) = v f i / (v f f * D.x i) * (D.x i / D.x k) ^ s * (s * T) := by field_simp
      _ ≤ _ := by
        refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left pw (by positivity)) (by positivity)
  · intro i hi
    obtain ⟨a1, a2⟩ := theta_time_le hD B i
    have xi := hD.x_pos i
    have pw : (D.x i / D.x k) ^ s ≤ 1 := rpow_le_one (by positivity) ((div_le_one xk).2 (h.last i (Finset.mem_sdiff.1 hi).1)) s0.le
    rw [ha _ xi]
    calc _ ≤ D.x i * (s * T * (1 / D.x i)) := by
          refine mul_le_mul a2 (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right pw xi.le) (by positivity)) (by positivity) xi.le
      _ = s * T := by field_simp
  · rw [cu _ (hD.e_nonneg k), ← hT]
    have : (D.e k / D.x k) ^ s ≤ (D.e k / D.x k) ^ S := by
      rcases ek.1.eq_or_lt with h0 | h0
      · rw [← h0, zero_rpow s0.ne', zero_rpow (by linarith)]
      · exact rpow_le_rpow_of_exponent_ge h0 ek.2.le hs
    nlinarith

/-- **Theorem 3** of additive_weibull.rst: the same without late entry. -/
theorem weibull_far_up_from_zero (h : Late D B w k J Bf v) (hD : D.Legal) (he : ∀ i, D.e i = 0) {xb s t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS1 : 1 ≤ S) (hs : S ≤ s)
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) (hf : D.Finite (weib xb s t) β) :
    D.logLik (weib xb s t) β ≤ ∑ f ∈ J, D.n f * log (sumA D Bf v f) - (∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.x i) +
      max 0 (weightF D * log (S * weightF D / (w k / D.x k * B.inf' ⟨k, h.mem⟩ fun i => half D B J i * D.x i / w i)) - weightF D) := by
  have ti : ∀ i, D.time i = D.x i := fun i => by rw [WatchData.time, he, sub_zero]
  have := weibull_far_up h hD hxb ht hS1 hs hSR hf
  simpa only [kappa, least, ti, he k, zero_div, zero_rpow (show S ≠ 0 by linarith), sub_zero, mul_one] using this

/-! ### A Gompertz rising far up -/

/-- `U / S`: `x / (1 - e ^ (- S x))`. -/
noncomputable def upFactor (x S : ℝ) : ℝ := x / (1 - exp (-(S * x)))

lemma upFactor_pos {x S : ℝ} (hx : 0 < x) (hS : 0 < S) : 0 < upFactor x S :=
  div_pos hx (sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS hx])))

/-- The Gompertz with a rising hazard, against its cumulative hazard `T` at the age `y`. -/
lemma gomp_against {xb a t y : ℝ} (hxb : 0 < xb) (ha : 0 < a) (ht : 0 < t) (hy : 0 < y) :
    let T := (gomp xb a t).cum y
    0 < T ∧ (∀ x, (gomp xb a t).haz x = a * T / (1 - exp (-(a * y))) * exp (-(a * (y - x)))) ∧
      ∀ x, (gomp xb a t).cum x = T * ((exp (a * x) - 1) / (exp (a * y) - 1)) := by
  intro T
  have T0 : 0 < T := (gomp_good hxb ht).cum_pos hy
  have e1 : 0 < exp (a * xb) - 1 := sub_pos.2 (one_lt_exp_iff.2 (by positivity))
  have e2 : 0 < exp (a * y) - 1 := sub_pos.2 (one_lt_exp_iff.2 (by positivity))
  have hT : T = t * ((exp (a * y) - 1) / (exp (a * xb) - 1)) := by simp only [T, gomp, if_neg ha.ne']
  refine ⟨T0, fun x => ?_, fun x => ?_⟩
  · have e3 : 1 - exp (-(a * y)) = (exp (a * y) - 1) * exp (-(a * y)) := by rw [sub_mul, ← exp_add]; simp
    have e4 : exp (-(a * (y - x))) = exp (a * x) * exp (-(a * y)) := by rw [← exp_add]; congr 1; ring
    have e5 := (exp_pos (-(a * y))).ne'
    rw [hT, e3, e4]
    simp only [gomp, if_neg ha.ne']
    field_simp
  · rw [hT]; simp only [gomp, if_neg ha.ne']; field_simp

/-- The ceiling of a Gompertz that rises, with the part `φ` of what `k` was watched through. -/
lemma gompertz_rising (h : Late D B w k J Bf v) (hD : D.Legal) {xb a t S φ : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : S ≤ a) (hφ0 : 0 < φ)
    (hφ : φ * (gomp xb a t).cum (D.x k) ≤ (gomp xb a t).cum (D.x k) - (gomp xb a t).cum (D.e k))
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      max 0 (weightF D * log (S * upFactor (D.x k) S * weightF D / kappa D B J w k ⟨k, h.mem⟩ φ) - weightF D) := by
  have a0 : 0 < a := hS.trans_le hs
  have xk := hD.x_pos k
  have hB := gomp_good (a := a) hxb ht
  obtain ⟨T0, ha, -⟩ := gomp_against hxb a0 ht xk
  set T := (gomp xb a t).cum (D.x k) with hT
  have c1 : 0 < 1 - exp (-(a * D.x k)) := sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos a0 xk]))
  have c2 : 0 < 1 - exp (-(S * D.x k)) := sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS xk]))
  have c3 : 1 - exp (-(S * D.x k)) ≤ 1 - exp (-(a * D.x k)) := sub_le_sub_left (exp_le_exp.2 (by nlinarith)) 1
  set u := a * D.x k * T / (1 - exp (-(a * D.x k))) with hu
  have u0 : 0 < u := by positivity
  have hz : ∀ x, (gomp xb a t).haz x = u / D.x k * exp (-(a * (D.x k - x))) := fun x => by rw [ha, hu]; field_simp
  refine rising_ceiling h hD hB (gomp_rises hxb a0.le ht) hf (a := fun f => sumV Bf v f / D.x k) (ϱ := fun f => D.x k - lastAge D Bf f) (q := upFactor (D.x k) S)
    (u := u) hS hs hSR (upFactor_pos xk hS) hφ0 u0 ?_ (fun f hf' => div_pos (sumV_pos h.balf h.memf hf') xk) ?_ ?_ hφ
  · rw [hu, upFactor, ← hT]
    calc a * D.x k * T / (1 - exp (-(a * D.x k))) ≤ a * D.x k * T / (1 - exp (-(S * D.x k))) := div_le_div_of_nonneg_left (by positivity) c2 c3
      _ = _ := by ring
  · intro f hf'
    obtain ⟨l0, l1, l2⟩ := lastAge_spec h hD hf'
    refine (haz_le (h.balf f hf') hf.1 (h.memf f hf')).trans ?_
    rw [sumV, Finset.sum_div, Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => ?_
    have v0 := (h.balf f hf').pos i hi
    have vf := (h.balf f hf').pos f (h.memf f hf')
    have pw : exp (-(a * (D.x k - D.x i))) ≤ exp (-(a * (D.x k - lastAge D Bf f))) := exp_le_exp.2 (by nlinarith [l2 i hi])
    rw [hz]
    calc v f i / v f f * (u / D.x k * exp (-(a * (D.x k - D.x i)))) ≤ v f i / v f f * (u / D.x k * exp (-(a * (D.x k - lastAge D Bf f)))) := by gcongr
      _ = _ := by ring
  · intro i hi
    obtain ⟨a1, a2⟩ := theta_time_le hD B i
    have l := h.last i (Finset.mem_sdiff.1 hi).1
    have pw : exp (-(a * (D.x k - D.x i))) ≤ 1 := exp_le_one_iff.2 (by nlinarith)
    rw [hz]
    calc _ ≤ D.x k * (u / D.x k * 1) := mul_le_mul (a2.trans l) (mul_le_mul_of_nonneg_left pw (by positivity)) (by positivity) xk.le
      _ = u := by field_simp

/-- **Theorem 12** of additive_weibull.rst, for a Gompertz that rises: with `k` seen last and `J` early, Theorem 8 with `log (θ Δ)` in the place of `log (θ x)` and
`1 - e ^ (- S Δ k)` in `κ`. -/
theorem gompertz_far_up (h : Late D B w k J Bf v) (hD : D.Legal) {xb a t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : S ≤ a)
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      max 0 (weightF D * log (S * upFactor (D.x k) S * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - exp (-(S * D.time k)))) - weightF D) := by
  have a0 : 0 < a := hS.trans_le hs
  have xk := hD.x_pos k
  have tk := hD.time_pos k
  obtain ⟨T0, -, cu⟩ := gomp_against hxb a0 ht xk
  refine gompertz_rising h hD hxb ht hS hs (sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS tk]))) ?_ hSR hf
  rw [cu (D.e k)]
  have e2 : 0 < exp (a * D.x k) - 1 := sub_pos.2 (one_lt_exp_iff.2 (by positivity))
  -- `(e^{a e} - 1) / (e^{a x} - 1) ≤ e^{-a (x - e)} ≤ e^{-S (x - e)}`
  have q : (exp (a * D.e k) - 1) / (exp (a * D.x k) - 1) ≤ exp (-(S * D.time k)) := by
    refine ((div_le_iff₀ e2).2 ?_).trans (exp_le_exp.2 (show -(a * D.time k) ≤ -(S * D.time k) by nlinarith))
    have : exp (-(a * D.time k)) * exp (a * D.x k) = exp (a * D.e k) := by rw [← exp_add]; congr 1; rw [WatchData.time]; ring
    have l1 : exp (-(a * D.time k)) ≤ 1 := exp_le_one_iff.2 (by nlinarith)
    rw [mul_sub, this]; linarith
  nlinarith

/-- **Theorem 12** of additive_weibull.rst for a Gompertz where `k` was watched from 0, whatever the entries of the others: the factor `1 - e ^ (- S Δ k)` of `κ` is not needed. -/
theorem gompertz_far_up_last_from_zero (h : Late D B w k J Bf v) (hD : D.Legal) (hk : D.e k = 0) {xb a t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : S ≤ a)
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      max 0 (weightF D * log (S * upFactor (D.x k) S * weightF D / kappa D B J w k ⟨k, h.mem⟩ 1) - weightF D) :=
  gompertz_rising (φ := 1) h hD hxb ht hS hs one_pos (by rw [hk, (gomp_good (a := a) hxb ht).cum_zero]; simp) hSR hf

/-- **Theorem 8** of additive_weibull.rst: without late entry. `U = S x k / (1 - e ^ (- S x k))`, and `κ` is that of Theorem 3. -/
theorem gompertz_far_up_from_zero (h : Late D B w k J Bf v) (hD : D.Legal) (he : ∀ i, D.e i = 0) {xb a t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : S ≤ a)
    (hSR : weightF D ≤ S * ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.x i) +
      max 0 (weightF D * log (S * D.x k / (1 - exp (-(S * D.x k))) * weightF D / (w k / D.x k * B.inf' ⟨k, h.mem⟩ fun i => half D B J i * D.x i / w i)) - weightF D) := by
  have ti : ∀ i, D.time i = D.x i := fun i => by rw [WatchData.time, he, sub_zero]
  have := gompertz_rising (φ := 1) h hD hxb ht hS hs one_pos (by rw [he k, (gomp_good (a := a) hxb ht).cum_zero]; simp) hSR hf
  simpa only [kappa, least, ti, mul_one, upFactor, mul_div_assoc] using this

end rising

/-! ### A Gompertz falling far down -/

section falling

variable {B : Finset ι} {w : ι → ℝ} {J : Finset ι} {Bf : ι → Finset ι} {v : ι → ι → ℝ}

open Classical in
/-- `m f`: the first of the last ages in the balance of `f`. -/
noncomputable def firstAge (D : WatchData ι p) (Bf : ι → Finset ι) (f : ι) : ℝ := if h : (Bf f).Nonempty then (Bf f).inf' h D.x else 0

lemma firstAge_spec {f : ι} (hm : f ∈ Bf f) : (∃ i ∈ Bf f, firstAge D Bf f = D.x i) ∧ ∀ i ∈ Bf f, firstAge D Bf f ≤ D.x i := by
  have ne : (Bf f).Nonempty := ⟨f, hm⟩
  rw [firstAge, dif_pos ne]
  exact ⟨Finset.exists_mem_eq_inf' ne D.x, fun i hi => Finset.inf'_le D.x hi⟩

/-- The Gompertz that falls at the rate `α`, as `τ α e ^ (- α x)`. -/
lemma gomp_falling {xb α t : ℝ} (hxb : 0 < xb) (hα : 0 < α) (ht : 0 < t) : ∃ τ, 0 < τ ∧ t = τ * (1 - exp (-(α * xb))) ∧
    (∀ x, (gomp xb (-α) t).haz x = τ * α * exp (-(α * x))) ∧ ∀ x, (gomp xb (-α) t).cum x = τ * (1 - exp (-(α * x))) := by
  have e1 : 0 < 1 - exp (-(α * xb)) := sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hα hxb]))
  have e2 : exp (-α * xb) - 1 ≠ 0 := by rw [neg_mul]; linarith
  have e3 : exp (-α * xb) - 1 = -(1 - exp (-(α * xb))) := by rw [neg_mul]; ring
  refine ⟨t / (1 - exp (-(α * xb))), by positivity, by field_simp, fun x => ?_, fun x => ?_⟩
  · simp only [gomp, if_neg (neg_ne_zero.2 hα.ne'), e3]
    generalize 1 - exp (-(α * xb)) = d at e1
    have := e1.ne'
    rw [neg_mul α x]; field_simp
  · simp only [gomp, if_neg (neg_ne_zero.2 hα.ne'), e3]
    generalize 1 - exp (-(α * xb)) = d at e1
    have := e1.ne'
    rw [neg_mul α x]; field_simp; ring

/-- The two ends of a falling Gompertz share this: `K` is what (c) gives of `τ e ^ (- α c)`. -/
lemma falling_ceiling (hD : D.Legal) (hJ : J ⊆ D.failed) (hne : J.Nonempty) (hbf : ∀ f ∈ J, Balance D (Bf f) (v f)) (hmf : ∀ f ∈ J, f ∈ Bf f) {xb α t τ κ c S : ℝ}
    (hxb : 0 < xb) (ht : 0 < t) (hτ : 0 < τ) (hhaz : ∀ x, (gomp xb (-α) t).haz x = τ * α * exp (-(α * x))) (hS : 0 < S) (hs : S ≤ α)
    (hR : ∑ f ∈ J, D.n f ≤ S * ∑ f ∈ J, D.n f * (firstAge D Bf f - c)) (hκ : 0 < κ) (hf : D.Finite (gomp xb (-α) t) β)
    (hc : κ * (τ * exp (-(α * c))) ≤ ∑ i ∈ B, half D B J i * D.loss (gomp xb (-α) t) β i) :
    D.logLik (gomp xb (-α) t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f) - (∑ f ∈ J, D.n f * (firstAge D Bf f - c)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) + (∑ f ∈ J, D.n f) * log (S * (∑ f ∈ J, D.n f) / κ) - ∑ f ∈ J, D.n f := by
  have α0 : 0 < α := hS.trans_le hs
  have hB := gomp_good (a := -α) hxb ht
  have hfall := gomp_falls (a := -α) hxb (by linarith) ht
  have hG : ∀ i, 0 ≤ D.loss (gomp xb (-α) t) β i := fun i => ((WatchData.additive_loss_nonneg hD hB hf.1 i).2.2 hfall).1
  have P := parts hD hf hG (B := B) (J := J) hJ (a := fun f => sumV Bf v f * exp (-(α * firstAge D Bf f))) (u := τ * α) (U := 1) (by positivity) one_pos
    (fun f hf' => ⟨mul_pos (sumV_pos hbf hmf hf') (exp_pos _), ?_⟩) (fun i _ => ?_) hc
  · rw [log_one, max_self, mul_zero, add_zero] at P
    set NJ := ∑ f ∈ J, D.n f with hNJ
    have NJ0 : 0 < NJ := Finset.sum_pos (fun i _ => hD.n_pos i) hne
    set R := ∑ f ∈ J, D.n f * (firstAge D Bf f - c) with hRdef
    have e : ∑ f ∈ J, D.n f * log (sumV Bf v f * exp (-(α * firstAge D Bf f))) = ∑ f ∈ J, D.n f * log (sumV Bf v f) - α * R - α * c * NJ := by
      rw [hRdef, hNJ, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun f hf' => by rw [log_mul (sumV_pos hbf hmf hf').ne' (exp_ne_zero _), log_exp]; ring
    -- with `τ' = τ e^{-α c}`: `log (κ τ' / N) ≤ κ τ' / N - 1` and `log (α / S) ≤ α / S - 1`
    set τ' := τ * exp (-(α * c)) with hτ'
    have t0 : 0 < τ' := by positivity
    have l1 : log (τ * α) = log (α / S) + log (κ * τ' / NJ) + log (S * NJ / κ) + α * c := by
      have : τ * α = α / S * (κ * τ' / NJ) * (S * NJ / κ) * exp (α * c) := by
        rw [hτ', exp_neg]; have := (exp_pos (α * c)).ne'; field_simp
      rw [this, log_mul (by positivity) (exp_ne_zero _), log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_exp]
    have a2 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < κ * τ' / NJ by positivity)) NJ0.le
    have a3 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < α / S by positivity)) NJ0.le
    have a5 : NJ * (κ * τ' / NJ - 1) = κ * τ' - NJ := by field_simp
    have a6 : NJ * (α / S - 1) ≤ R * (α - S) := by
      have : NJ * (α / S - 1) = NJ / S * (α - S) := by field_simp
      rw [this]
      exact mul_le_mul_of_nonneg_right ((div_le_iff₀ hS).2 (by linarith)) (by linarith)
    rw [e, l1] at P
    nlinarith
  · obtain ⟨-, l2⟩ := firstAge_spec (D := D) (hmf f hf')
    refine (haz_le (hbf f hf') hf.1 (hmf f hf')).trans ?_
    rw [sumV, Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => ?_
    have v0 := (hbf f hf').pos i hi
    have vf := (hbf f hf').pos f (hmf f hf')
    have pw : exp (-(α * D.x i)) ≤ exp (-(α * firstAge D Bf f)) := exp_le_exp.2 (by nlinarith [l2 i hi])
    rw [hhaz]
    calc v f i / v f f * (τ * α * exp (-(α * D.x i))) ≤ v f i / v f f * (τ * α * exp (-(α * firstAge D Bf f))) := by gcongr
      _ = _ := by ring
  · exact (mul_nonpos_of_nonneg_of_nonpos (theta_time_le hD B i).1.le (WatchData.shift_fall hD hB hfall i)).trans zero_le_one

/-- **Theorem 13** of additive_weibull.rst. A Gompertz that falls at the rate `S` or faster, with late entry: `J` are failures, not none, each in a balance, and `j` a unit of the
balance `B` with `R = ∑ n f (m f - e j) > 0` (which `N_J ≤ S R` says for `S > 0`). -/
theorem gompertz_far_down (hD : D.Legal) (hJ : J ⊆ D.failed) (hne : J.Nonempty) (hbf : ∀ f ∈ J, Balance D (Bf f) (v f)) (hmf : ∀ f ∈ J, f ∈ Bf f) (hbal : Balance D B w)
    {j : ι} (hj : j ∈ B) {xb a t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : a ≤ -S)
    (hR : ∑ f ∈ J, D.n f ≤ S * ∑ f ∈ J, D.n f * (firstAge D Bf f - D.e j)) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f) - (∑ f ∈ J, D.n f * (firstAge D Bf f - D.e j)) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
      (∑ f ∈ J, D.n f) * log (S * (∑ f ∈ J, D.n f) / (w j / D.time j * (1 - exp (-(S * D.time j))) * least D B J w ⟨j, hj⟩)) - ∑ f ∈ J, D.n f := by
  obtain ⟨α, rfl⟩ : ∃ α, a = -α := ⟨-a, by ring⟩
  have hs' : S ≤ α := by linarith
  have α0 : 0 < α := hS.trans_le hs'
  obtain ⟨τ, τ0, -, hh, hcu⟩ := gomp_falling hxb α0 ht
  have hB := gomp_good (a := -α) hxb ht
  have hfall := gomp_falls (a := -α) hxb (by linarith) ht
  have hG : ∀ i, 0 ≤ D.loss (gomp xb (-α) t) β i := fun i => ((WatchData.additive_loss_nonneg hD hB hf.1 i).2.2 hfall).1
  have tj := hD.time_pos j
  have wj := hbal.pos j hj
  have l := least_pos (J := J) hD hbal ⟨j, hj⟩
  have c0 : 0 < 1 - exp (-(S * D.time j)) := sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS tj]))
  refine falling_ceiling (B := B) hD hJ hne hbf hmf hxb ht τ0 hh hS hs' hR (by positivity) hf ((le_trans ?_ (balance_loss hD hG hbal ⟨j, hj⟩)))
  have one : w j / D.time j * ((gomp xb (-α) t).cum (D.x j) - (gomp xb (-α) t).cum (D.e j)) ≤
      ∑ i ∈ B, w i / D.time i * ((gomp xb (-α) t).cum (D.x i) - (gomp xb (-α) t).cum (D.e i)) :=
    Finset.single_le_sum (f := fun i => w i / D.time i * ((gomp xb (-α) t).cum (D.x i) - (gomp xb (-α) t).cum (D.e i))) (fun i hi =>
      mul_nonneg (div_pos (hbal.pos i hi) (hD.time_pos i)).le (sub_pos.2 (hB.cum_lt (hD.e_nonneg i) (hD.e_lt i))).le) hj
  have e : (gomp xb (-α) t).cum (D.x j) - (gomp xb (-α) t).cum (D.e j) = τ * exp (-(α * D.e j)) * (1 - exp (-(α * D.time j))) := by
    have : exp (-(α * D.x j)) = exp (-(α * D.e j)) * exp (-(α * D.time j)) := by rw [← exp_add, WatchData.time]; congr 1; ring
    rw [hcu, hcu, this]; ring
  have m : 1 - exp (-(S * D.time j)) ≤ 1 - exp (-(α * D.time j)) := sub_le_sub_left (exp_le_exp.2 (by nlinarith)) 1
  calc _ = least D B J w ⟨j, hj⟩ * (w j / D.time j * (τ * exp (-(α * D.e j)) * (1 - exp (-(S * D.time j))))) := by ring
    _ ≤ least D B J w ⟨j, hj⟩ * (w j / D.time j * (τ * exp (-(α * D.e j)) * (1 - exp (-(α * D.time j))))) := by gcongr
    _ ≤ _ := by rw [← e]; exact mul_le_mul_of_nonneg_left one l.le

/-- **Theorem 13**, its last claim: such `J`, `B` and `j` exist as soon as some failure `f` is in a balance: `J = {f}`, its balance, and the unit of it that was seen the shortest. -/
theorem gompertz_far_down_exists (hD : D.Legal) {f : ι} (hf : f ∈ D.failed) {Bf₀ : Finset ι} {w₀ : ι → ℝ} (hb : Balance D Bf₀ w₀) (hm : f ∈ Bf₀) :
    ∃ j ∈ Bf₀, 0 < ∑ i ∈ ({f} : Finset ι), D.n i * (firstAge D (fun _ => Bf₀) i - D.e j) := by
  obtain ⟨⟨j, hj, e⟩, -⟩ := firstAge_spec (D := D) (Bf := fun _ => Bf₀) hm
  refine ⟨j, hj, ?_⟩
  rw [Finset.sum_singleton, e]
  exact mul_pos (hD.n_pos f) (hD.time_pos j)

/-- **Theorem 9** of additive_weibull.rst: a Gompertz that falls far down, without late entry; `xb` is no less than any age. -/
theorem gompertz_far_down_from_zero (hD : D.Legal) (he : ∀ i, D.e i = 0) (hJ : J ⊆ D.failed) (hne : J.Nonempty) (hbf : ∀ f ∈ J, Balance D (Bf f) (v f))
    (hmf : ∀ f ∈ J, f ∈ Bf f) (hbal : Balance D B w) (hB0 : B.Nonempty) {xb a t S : ℝ} (hxb : 0 < xb) (ht : 0 < t) (hS : 0 < S) (hs : a ≤ -S)
    (hR : ∑ f ∈ J, D.n f ≤ S * ∑ f ∈ J, D.n f * firstAge D Bf f) (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f * (1 / (1 - exp (-(S * xb))))) - (∑ f ∈ J, D.n f * firstAge D Bf f) * S -
      ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.x i) +
      (∑ f ∈ J, D.n f) * log (S * (∑ f ∈ J, D.n f) / ((B.inf' hB0 fun i => half D B J i * D.x i / w i) * ∑ i ∈ B, w i / D.x i * (1 - exp (-(S * D.x i))))) - ∑ f ∈ J, D.n f := by
  obtain ⟨α, rfl⟩ : ∃ α, a = -α := ⟨-a, by ring⟩
  have hs' : S ≤ α := by linarith
  have α0 : 0 < α := hS.trans_le hs'
  have ti : ∀ i, D.time i = D.x i := fun i => by rw [WatchData.time, he, sub_zero]
  obtain ⟨τ, τ0, -, hh, hcu⟩ := gomp_falling hxb α0 ht
  have hB := gomp_good (a := -α) hxb ht
  have hfall := gomp_falls (a := -α) hxb (by linarith) ht
  have hG : ∀ i, 0 ≤ D.loss (gomp xb (-α) t) β i := fun i => ((WatchData.additive_loss_nonneg hD hB hf.1 i).2.2 hfall).1
  have l := least_pos (J := J) hD hbal hB0
  have s0 : 0 < ∑ i ∈ B, w i / D.x i * (1 - exp (-(S * D.x i))) := Finset.sum_pos (fun i hi =>
    mul_pos (div_pos (hbal.pos i hi) (hD.x_pos i)) (sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS (hD.x_pos i)])))) hB0
  have key := falling_ceiling (B := B) (c := 0) (κ := least D B J w hB0 * ∑ i ∈ B, w i / D.x i * (1 - exp (-(S * D.x i)))) hD hJ hne hbf hmf hxb ht τ0 hh hS hs'
    (by simpa using hR) (by positivity) hf (by
      refine le_trans ?_ (balance_loss hD hG hbal hB0)
      rw [mul_zero, neg_zero, exp_zero, mul_one, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ l.le
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun i hi => ?_
      have w0 := hbal.pos i hi
      have xi := hD.x_pos i
      have m : 1 - exp (-(S * D.x i)) ≤ 1 - exp (-(α * D.x i)) := sub_le_sub_left (exp_le_exp.2 (by nlinarith)) 1
      rw [ti, he, hB.cum_zero, sub_zero, hcu]
      calc w i / D.x i * (1 - exp (-(S * D.x i))) * τ ≤ w i / D.x i * (1 - exp (-(α * D.x i))) * τ := by gcongr
        _ = _ := by ring)
  simp only [sub_zero, least, ti] at key
  refine key.trans ?_
  have c1 : 1 ≤ 1 / (1 - exp (-(S * xb))) := by
    rw [le_div_iff₀ (sub_pos.2 (exp_lt_one_iff.2 (by nlinarith [mul_pos hS hxb])))]; linarith [exp_pos (-(S * xb))]
  have : ∑ f ∈ J, D.n f * log (sumV Bf v f) ≤ ∑ f ∈ J, D.n f * log (sumV Bf v f * (1 / (1 - exp (-(S * xb))))) :=
    Finset.sum_le_sum fun f hf' => mul_le_mul_of_nonneg_left (log_le_log (sumV_pos hbf hmf hf') (le_mul_of_one_le_right (sumV_pos hbf hmf hf').le c1)) (hD.n_pos f).le
  linarith

end falling

end Surpyval.AdditiveWeibullFar

#print axioms Surpyval.AdditiveWeibullFar.weibull_far_up
#print axioms Surpyval.AdditiveWeibullFar.weibull_far_up_from_zero
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_up
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_up_from_zero
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_down
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_down_exists
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_down_from_zero
#print axioms Surpyval.AdditiveWeibullFar.gompertz_far_up_last_from_zero
