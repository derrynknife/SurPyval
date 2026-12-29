import SurpyvalProofs.CountingPeaksEnds
import SurpyvalProofs.OneCurve
import SurpyvalProofs.SolvedManyPeaksRanges

/-!
# The count for a Gompertz and a Weibull

**Theorems 4 and 5** of `docs/proofs/counting_peaks.rst` for the likelihoods of `Definitions.lean` and `GompertzRows.lean`. A row is of the page's kind (`Row.Through`) if its unit was watched from `l` on, up to an age after that at which it failed or was still
running, and only a failure has an end of its window. `gompUnits` and `weibUnits` are the units of `CountingPeaksWindows.lean` for such rows, and their log-likelihoods are these likelihoods (`gomp_lik`, `weib_lik`; for the Weibull but for a number that no
parameter changes).
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksUnits

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSteps CountingPeaksEnds

/-- A failure at a known age, or a unit still running in a window without an end, each watched for some time. -/
def _root_.Surpyval.Row.Through (row : Row) : Prop := row.Legal ∧ row.l < row.aliveAt ∧ ((∃ x, row.seen = .failedAt x) ∨ (∃ x, row.seen = .running x) ∧ row.r = ⊤)

/-- The end of the window, where there is one. -/
noncomputable def windowEnd (row : Row) : ℝ := row.r.untopD 0

variable {ι : Type*} [Fintype ι]

open Classical in
/-- The failures without an end of their own. -/
noncomputable def openOnes (D : ι → Row) : Finset ι := Finset.univ.filter fun i => (∃ x, (D i).seen = .failedAt x) ∧ (D i).r = ⊤
open Classical in
/-- The failures with one. -/
noncomputable def shutOnes (D : ι → Row) : Finset ι := Finset.univ.filter fun i => (∃ x, (D i).seen = .failedAt x) ∧ (D i).r ≠ ⊤

variable {D : ι → Row}

lemma mem_open {i : ι} : i ∈ openOnes D ↔ (∃ x, (D i).seen = .failedAt x) ∧ (D i).r = ⊤ := by simp [openOnes]
lemma mem_shut {i : ι} : i ∈ shutOnes D ↔ (∃ x, (D i).seen = .failedAt x) ∧ (D i).r ≠ ⊤ := by simp [shutOnes]

lemma ones_disjoint : Disjoint (openOnes D) (shutOnes D) := Finset.disjoint_left.mpr fun i h1 h2 => (mem_shut.mp h2).2 (mem_open.mp h1).2

lemma ones_some (hf : ∃ i x, (D i).seen = .failedAt x) : (openOnes D).Nonempty ∨ (shutOnes D).Nonempty := by
  obtain ⟨i, x, hx⟩ := hf
  by_cases hr : (D i).r = ⊤
  · exact Or.inl ⟨i, mem_open.mpr ⟨⟨x, hx⟩, hr⟩⟩
  · exact Or.inr ⟨i, mem_shut.mpr ⟨⟨x, hx⟩, hr⟩⟩

lemma shut_end (h : ∀ i, (D i).Through) {i : ι} (hi : i ∈ shutOnes D) : (D i).aliveAt ≤ windowEnd (D i) ∧ (D i).r = (windowEnd (D i) : ℝ) := by
  obtain ⟨⟨x, hx⟩, hr⟩ := mem_shut.mp hi
  have hl := (h i).1
  obtain ⟨t, ht⟩ := WithTop.ne_top_iff_exists.mp hr
  have e : windowEnd (D i) = t := by unfold windowEnd; rw [← ht]; rfl
  refine ⟨?_, by rw [e, ht]⟩
  have k := hl.2.2
  rw [hx] at k
  have k : (x : WithTop ℝ) ≤ (D i).r := k.2
  rw [← ht] at k
  rw [e]
  have : (D i).aliveAt = x := by unfold Row.aliveAt; rw [hx]
  rw [this]; exact WithTop.coe_le_coe.mp k

/-- A sum over all units of what each kind adds. -/
lemma sum_kinds (h : ∀ i, (D i).Through) {f a u w : ι → ℝ} (hO : ∀ i ∈ openOnes D, f i = a i - w i) (hU : ∀ i ∈ shutOnes D, f i = u i - w i) (hR : ∀ i, i ∉ openOnes D → i ∉ shutOnes D → f i = -w i) :
    ∑ i, f i = ∑ i ∈ openOnes D, a i + ∑ i ∈ shutOnes D, u i - ∑ i, w i := by
  classical
  have e : ∀ i, f i = (if i ∈ openOnes D then a i else 0) + (if i ∈ shutOnes D then u i else 0) - w i := fun i => by
    by_cases h1 : i ∈ openOnes D
    · have h2 : i ∉ shutOnes D := Finset.disjoint_left.mp ones_disjoint h1
      rw [ite_eq_left h1, ite_eq_right h2, hO i h1]; ring
    · by_cases h2 : i ∈ shutOnes D
      · rw [ite_eq_right h1, ite_eq_left h2, hU i h2]; ring
      · rw [ite_eq_right h1, ite_eq_right h2, hR i h1 h2]; ring
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_ite_mem, Finset.sum_ite_mem, Finset.univ_inter, Finset.univ_inter]

/-! ## The Gompertz -/

/-- The rows as units on the line of ages. -/
noncomputable def gompUnits (D : ι → Row) : Watched ι := onLine (openOnes D) (shutOnes D) (fun i => (D i).n) (fun i => (D i).l) (fun i => (D i).aliveAt) fun i => windowEnd (D i)

lemma gomp_good (h : ∀ i, (D i).Through) (hf : ∃ i x, (D i).seen = .failedAt x) : Good (gompUnits D) :=
  onLine_good ones_disjoint (ones_some hf) (fun i => (h i).1.1) (fun i => (h i).2.1) fun _ hi => (shut_end h hi).1

/-- The log-likelihood of a Gompertz with the hazard `θ e ^ (b t)`. -/
noncomputable def gompLikOf (D : ι → Row) (b θ : ℝ) : ℝ := gompLogLik (Finset.univ.toList.map D) b θ

lemma gomp_lik (h : ∀ i, (D i).Through) {b θ : ℝ} (hθ : 0 < θ) : gompLikOf D b θ = (gompUnits D).lik b θ := by
  have hl : ∀ row ∈ Finset.univ.toList.map D, row.Legal := fun row hr => by obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr; exact (h i).1
  have s : gompLikOf D b θ = ∑ i, (D i).gValue b θ := by
    unfold gompLikOf; rw [gompLogLik_eq hl b hθ, sumRows, List.map_map, Finset.sum_map_toList]; rfl
  rw [s, sum_kinds h (a := fun i => (D i).n * (log θ + b * (D i).aliveAt)) (u := fun i => (D i).n * (log θ + b * (D i).aliveAt - log (1 - exp (-(θ * ageSize (D i).l (windowEnd (D i)) b)))))
    (w := fun i => θ * ((D i).n * ageSize (D i).l (D i).aliveAt b)) (fun i hi => ?_) (fun i hi => ?_) fun i h1 h2 => ?_, ← Finset.mul_sum]
  · rfl
  · obtain ⟨⟨x, hx⟩, hr⟩ := mem_open.mp hi
    have e1 : (D i).exact = 1 := by unfold Row.exact; rw [hx]
    have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]
    unfold Row.gValue; rw [e1, e2, hr]; simp only [gEnd_top]; ring
  · obtain ⟨⟨x, hx⟩, -⟩ := mem_shut.mp hi
    have e1 : (D i).exact = 1 := by unfold Row.exact; rw [hx]
    have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]
    unfold Row.gValue; rw [e1, e2, (shut_end h hi).2]; simp only [gEnd_top, gEnd_coe]; ring
  · rcases (h i).2.2 with ⟨x, hx⟩ | ⟨⟨x, hx⟩, hr⟩
    · by_cases hr : (D i).r = ⊤
      · exact absurd (mem_open.mpr ⟨⟨x, hx⟩, hr⟩) h1
      · exact absurd (mem_shut.mpr ⟨⟨x, hx⟩, hr⟩) h2
    · have e1 : (D i).exact = 0 := by unfold Row.exact; rw [hx]
      have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]; exact hr
      unfold Row.gValue; rw [e1, e2, hr]; simp only [gEnd_top]; ring

/-! ## The Weibull -/

lemma ageVar_pos {p q b : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : 0 < ageVar p q b := by
  rcases hp.eq_or_lt with e | h0
  · subst e
    unfold ageVar; rw [zero_rpow hb.ne']; simp; positivity
  · have h2 := (hasDeriv_ageMean (exp_pos (log p)).le (exp_lt_exp.mpr (log_lt_log h0 hpq)) hb).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun x hx => ageTilt_haz (log_lt_log h0 hpq) hx)
    have := (hasDeriv_ageTilt (log_lt_log h0 hpq) b).unique h2
    rw [exp_log h0, exp_log (h0.trans hpq)] at this
    rw [← this]; exact ageSpread_pos (log_lt_log h0 hpq) b

lemma haz_sized {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : Sized (Ioi 0) (hazSize p q) (ageMean p q) (ageVar p q) :=
  ⟨fun _ hb => hazSize_pos hp hpq hb, fun _ hb => hasDeriv_hazSize hp hpq hb, fun _ hb => hasDeriv_ageMean hp hpq hb, fun _ hb => ageVar_pos hp hpq hb, fun b hb => by
    have := SolvedManyPeaksRanges.near_var (b := b) (c := 0) hb hp hpq
    exact (ContinuousAt.comp (g := fun x : ℝ × ℝ => ageVar p q x.1) (f := fun b : ℝ => (b, (0:ℝ))) this (continuousAt_id.prodMk continuousAt_const)).continuousWithinAt⟩

/-- The rows as units, with the logs of the ages: the size of a stretch is `(x ^ b - l ^ b) / b`, the integral of `e ^ (b y)` over the logs. -/
noncomputable def weibUnits (D : ι → Row) : Watched ι where
  B := Ioi 0
  O := openOnes D
  U := shutOnes D
  n i := (D i).n
  x i := log (D i).aliveAt
  E₀ i := hazSize (D i).l (D i).aliveAt
  m₀ i := ageMean (D i).l (D i).aliveAt
  v₀ i := ageVar (D i).l (D i).aliveAt
  E₁ i := hazSize (D i).l (windowEnd (D i))
  m₁ i := ageMean (D i).l (windowEnd (D i))
  v₁ i := ageVar (D i).l (windowEnd (D i))

lemma weib_good (h : ∀ i, (D i).Through) (hf : ∃ i x, (D i).seen = .failedAt x) : Good (weibUnits D) :=
  ⟨isOpen_Ioi, ones_disjoint, ones_some hf, fun i => (h i).1.1, fun i => haz_sized (h i).1.2.1 (h i).2.1, fun i hi => haz_sized (h i).1.2.1 ((h i).2.1.trans_le (shut_end h hi).1)⟩

/-- The log-likelihood of a Weibull with the shape `b` and the hazard `θ t ^ (b - 1)`. -/
noncomputable def weibLikOf (D : ι → Row) (b θ : ℝ) : ℝ := rateLik (Finset.univ.toList.map D) b (θ / b)

lemma weib_lik (h : ∀ i, (D i).Through) {b θ : ℝ} (hb : 0 < b) (hθ : 0 < θ) : weibLikOf D b θ = (weibUnits D).lik b θ - ∑ i, (D i).n * ((D i).exact * log (D i).aliveAt) := by
  have hl : ∀ row ∈ Finset.univ.toList.map D, row.Legal := fun row hr => by obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr; exact (h i).1
  have s : weibLikOf D b θ = ∑ i, (D i).valueAt b θ := by
    unfold weibLikOf; rw [logLik_sumRows hl hb hθ, sumRows, List.map_map, Finset.sum_map_toList]; rfl
  rw [s, eq_sub_iff_add_eq, ← Finset.sum_add_distrib, sum_kinds h (a := fun i => (D i).n * (log θ + b * log (D i).aliveAt)) (u := fun i => (D i).n * (log θ + b * log (D i).aliveAt - log (1 - exp (-(θ * hazSize (D i).l (windowEnd (D i)) b)))))
    (w := fun i => θ * ((D i).n * hazSize (D i).l (D i).aliveAt b)) (fun i hi => ?_) (fun i hi => ?_) fun i h1 h2 => ?_, ← Finset.mul_sum]
  · rfl
  · obtain ⟨⟨x, hx⟩, hr⟩ := mem_open.mp hi
    have e1 : (D i).exact = 1 := by unfold Row.exact; rw [hx]
    have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]
    unfold Row.valueAt; rw [e1, e2, hr]; simp only [gEnd_top]; ring
  · obtain ⟨⟨x, hx⟩, -⟩ := mem_shut.mp hi
    have e1 : (D i).exact = 1 := by unfold Row.exact; rw [hx]
    have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]
    unfold Row.valueAt; rw [e1, e2, (shut_end h hi).2]; simp only [gEnd_top, gEnd_coe]; ring
  · rcases (h i).2.2 with ⟨x, hx⟩ | ⟨⟨x, hx⟩, hr⟩
    · by_cases hr : (D i).r = ⊤
      · exact absurd (mem_open.mpr ⟨⟨x, hx⟩, hr⟩) h1
      · exact absurd (mem_shut.mpr ⟨⟨x, hx⟩, hr⟩) h2
    · have e1 : (D i).exact = 0 := by unfold Row.exact; rw [hx]
      have e2 : (D i).goneBy = ⊤ := by unfold Row.goneBy; rw [hx]; exact hr
      unfold Row.valueAt; rw [e1, e2, hr]; simp only [gEnd_top]; ring

end Surpyval.CountingPeaksUnits
