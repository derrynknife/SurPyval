import SurpyvalProofs.GrowthMeans

/-!
# Growth models: the data, the models, and the best scale

`docs/proofs/growth.rst`: "The data and the scale", Theorem 1 and the table of "One shape".

A model has the rate `A g_s(t)`. The data (`History`) are events at the times `x i`, `w i` of them at each, counts `n k` in the intervals from `l k` to `r k`, and the stretches from `a j` to `e j` over which the systems were watched. `growthLik` is the log-likelihood of a Poisson process, but for the logs of the factorials of the counts, in which no parameter is.

On the scale `z` each integral of the rate is one of `ρ(z) e^(s z)` over an interval (`rate_span`), with `ρ = 1`, or `ρ = -z` for `YamadaDelayedS`. An interval from the time 0 of a power law has no start there.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthRates

open GrowthMeans

/-- What was seen. -/
structure History (ι κ σ : Type*) where
  x : ι → ℝ
  w : ι → ℝ
  l : κ → ℝ
  r : κ → ℝ
  n : κ → ℝ
  a : σ → ℝ
  e : σ → ℝ

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ]

/-- There is an event, and every event is in a stretch that was watched. -/
structure History.Legal (D : History ι κ σ) : Prop where
  w_pos : ∀ i, 0 < D.w i
  n_pos : ∀ k, 0 < D.n k
  l_nonneg : ∀ k, 0 ≤ D.l k
  l_lt : ∀ k, D.l k < D.r k
  a_nonneg : ∀ j, 0 ≤ D.a j
  a_lt : ∀ j, D.a j < D.e j
  x_in : ∀ i, ∃ j, D.a j ≤ D.x i ∧ D.x i ≤ D.e j
  k_in : ∀ k, ∃ j, D.a j ≤ D.l k ∧ D.r k ≤ D.e j
  some_event : Nonempty (ι ⊕ κ)

/-- How many events there are. -/
def History.N (D : History ι κ σ) : ℝ := ∑ i, D.w i + ∑ k, D.n k

/-- The integral of the rate over all that was watched: `G` of the page. -/
noncomputable def History.G (D : History ι κ σ) (g : ℝ → ℝ) : ℝ := ∑ j, ∫ t in (D.a j)..(D.e j), g t

/-- The log-likelihood of the rate `A g`. -/
noncomputable def growthLik (D : History ι κ σ) (g : ℝ → ℝ) (A : ℝ) : ℝ :=
  ∑ i, D.w i * log (A * g (D.x i)) + ∑ k, D.n k * log (∫ t in (D.l k)..(D.r k), A * g t) - A * D.G g

/-- `P` of the page: the log-likelihood at the best scale, but for `N log N - N`. -/
noncomputable def profile (D : History ι κ σ) (g : ℝ → ℝ) : ℝ :=
  ∑ i, D.w i * log (g (D.x i)) + ∑ k, D.n k * log (∫ t in (D.l k)..(D.r k), g t) - D.N * log (D.G g)

/-- Every term is finite. -/
structure History.Finite (D : History ι κ σ) (g : ℝ → ℝ) : Prop where
  at_x : ∀ i, 0 < g (D.x i)
  over_k : ∀ k, 0 < ∫ t in (D.l k)..(D.r k), g t
  over_all : 0 < D.G g

variable {D : History ι κ σ} {g : ℝ → ℝ}

lemma History.Legal.N_pos (h : D.Legal) : 0 < D.N := by
  have a : 0 ≤ ∑ i, D.w i := Finset.sum_nonneg fun i _ => (h.w_pos i).le
  have b : 0 ≤ ∑ k, D.n k := Finset.sum_nonneg fun k _ => (h.n_pos k).le
  obtain ⟨i | k⟩ := h.some_event
  · exact add_pos_of_pos_of_nonneg (Finset.sum_pos (fun i _ => h.w_pos i) ⟨i, Finset.mem_univ i⟩) b
  · exact add_pos_of_nonneg_of_pos a (Finset.sum_pos (fun k _ => h.n_pos k) ⟨k, Finset.mem_univ k⟩)

/-- **Theorem 1** of growth.rst: the log-likelihood in the scale, with `ρ = A G / N`. -/
theorem growth_scale (h : D.Legal) (hf : D.Finite g) {A : ℝ} (hA : 0 < A) :
    growthLik D g A = profile D g + D.N * log D.N - D.N - D.N * (A * D.G g / D.N - 1 - log (A * D.G g / D.N)) := by
  have hN := h.N_pos
  have hG := hf.over_all
  have e1 : ∀ i, D.w i * log (A * g (D.x i)) = D.w i * log A + D.w i * log (g (D.x i)) := fun i => by rw [log_mul hA.ne' (hf.at_x i).ne']; ring
  have e2 : ∀ k, D.n k * log (∫ t in (D.l k)..(D.r k), A * g t) = D.n k * log A + D.n k * log (∫ t in (D.l k)..(D.r k), g t) := fun k => by
    rw [intervalIntegral.integral_const_mul, log_mul hA.ne' (hf.over_k k).ne']; ring
  unfold growthLik profile
  simp only [e1, e2, Finset.sum_add_distrib, ← Finset.sum_mul]
  have e3 : (∑ i, D.w i) = D.N - ∑ k, D.n k := by unfold History.N; ring
  rw [log_div (mul_pos hA hG).ne' hN.ne', log_mul hA.ne' hG.ne', e3]
  field_simp; ring

/-- **Theorem 1** of growth.rst: `A = N / G` is the best scale and the only one. -/
theorem growth_best_scale (h : D.Legal) (hf : D.Finite g) :
    growthLik D g (D.N / D.G g) = profile D g + D.N * log D.N - D.N ∧ ∀ A, 0 < A → A ≠ D.N / D.G g → growthLik D g A < growthLik D g (D.N / D.G g) := by
  have hN := h.N_pos
  have hG := hf.over_all
  have e : growthLik D g (D.N / D.G g) = profile D g + D.N * log D.N - D.N := by
    rw [growth_scale h hf (div_pos hN hG), div_mul_cancel₀ _ hG.ne', div_self hN.ne', log_one]; ring
  refine ⟨e, fun A hA hne => ?_⟩
  rw [e, growth_scale h hf hA]
  have hr : A * D.G g / D.N ≠ 1 := fun e1 => hne (by rw [eq_div_iff hG.ne']; rwa [div_eq_one_iff_eq hN.ne'] at e1)
  have := log_lt_sub_one_of_pos (div_pos (mul_pos hA hG) hN) hr
  have := mul_pos hN (show 0 < A * D.G g / D.N - 1 - log (A * D.G g / D.N) by linarith)
  linarith

/-- A number that multiplies the rate does not change `P`. -/
theorem growth_profile_scale (hf : D.Finite g) {c : ℝ} (hc : 0 < c) : profile D (fun t => c * g t) = profile D g := by
  have eG : D.G (fun t => c * g t) = c * D.G g := by unfold History.G; rw [Finset.mul_sum]; simp only [intervalIntegral.integral_const_mul]
  unfold profile
  rw [eG, log_mul hc.ne' hf.over_all.ne']
  have e1 : ∀ i, D.w i * log (c * g (D.x i)) = D.w i * log c + D.w i * log (g (D.x i)) := fun i => by rw [log_mul hc.ne' (hf.at_x i).ne']; ring
  have e2 : ∀ k, D.n k * log (∫ t in (D.l k)..(D.r k), c * g t) = D.n k * log c + D.n k * log (∫ t in (D.l k)..(D.r k), g t) := fun k => by
    rw [intervalIntegral.integral_const_mul, log_mul hc.ne' (hf.over_k k).ne']; ring
  simp only [e1, e2, Finset.sum_add_distrib, ← Finset.sum_mul]
  unfold History.N; ring

/-! ## The models with one shape -/

/-- The table of the page, but for `MusaOkumoto`. `power` is `CrowAMSAA` and `Duane`. -/
inductive Kind
  | goel | yamada | rayleigh | power | cox

/-- `z` of the table. -/
noncomputable def Kind.z : Kind → ℝ → ℝ
  | goel, t => -t
  | yamada, t => -t
  | rayleigh, t => -t ^ 2 / 2
  | power, t => log t
  | cox, t => t

/-- `h` of the table. -/
noncomputable def Kind.h : Kind → ℝ → ℝ
  | goel, _ => 1
  | yamada, t => t
  | rayleigh, t => t
  | power, t => 1 / t
  | cox, _ => 1

/-- The shapes. -/
def Kind.shapes : Kind → Set ℝ
  | cox => univ
  | _ => Ioi 0

/-- The rate, to a scale. -/
noncomputable def Kind.rate (K : Kind) (s t : ℝ) : ℝ := K.h t * exp (s * K.z t)

/-- The rate of `MusaOkumoto`, to a scale. -/
noncomputable def musa (s t : ℝ) : ℝ := 1 / (1 + s * t)

/-- The rates of the models of the package in their own parameters. -/
theorem growth_models (t : ℝ) :
    (∀ a b, a * b * exp (-b * t) = a * b * Kind.goel.rate b t) ∧
    (∀ a b, a * b ^ 2 * t * exp (-b * t) = a * b ^ 2 * Kind.yamada.rate b t) ∧
    (∀ K c, 0 < c → K * t / c ^ 2 * exp (-t ^ 2 / (2 * c ^ 2)) = K / c ^ 2 * Kind.rayleigh.rate (1 / c ^ 2) t) ∧
    (0 < t → ∀ α β, 0 < α → β / α * (t / α) ^ (β - 1) = β * α ^ (-β) * Kind.power.rate β t) ∧
    (0 < t → ∀ α b, b * α * t ^ (α - 1) = b * α * Kind.power.rate α t) ∧
    (∀ α β, exp (α + β * t) = exp α * Kind.cox.rate β t) ∧
    (∀ lam θ, lam / (1 + lam * θ * t) = lam * musa (lam * θ) t) := by
  refine ⟨fun a b => ?_, fun a b => ?_, fun K c hc => ?_, fun ht α β hα => ?_, fun ht α b => ?_, fun α β => ?_, fun lam θ => ?_⟩
  · simp only [Kind.rate, Kind.h, Kind.z]; ring_nf
  · simp only [Kind.rate, Kind.h, Kind.z]; ring_nf
  · simp only [Kind.rate, Kind.h, Kind.z]
    have : 1 / c ^ 2 * (-t ^ 2 / 2) = -t ^ 2 / (2 * c ^ 2) := by field_simp
    rw [this]; ring
  · simp only [Kind.rate, Kind.h, Kind.z]
    rw [mul_comm β (log t), ← rpow_def_of_pos ht, div_rpow ht.le hα.le, rpow_sub_one ht.ne', rpow_sub_one hα.ne', rpow_neg hα.le]
    have := (rpow_pos_of_pos hα β).ne'
    field_simp
  · simp only [Kind.rate, Kind.h, Kind.z]
    rw [mul_comm α (log t), ← rpow_def_of_pos ht, rpow_sub_one ht.ne']; field_simp
  · simp only [Kind.rate, Kind.h, Kind.z]; rw [exp_add]; ring
  · simp only [musa]; ring

end Surpyval.GrowthRates
