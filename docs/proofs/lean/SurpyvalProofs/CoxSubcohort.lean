import SurpyvalProofs.CoxRows

/-!
# A case that can be missing from its own risk set

`docs/proofs/cox.rst`, Theorem 5: Self-Prentice's pseudo-likelihood and `borgan-i`'s, which compare each case with the
subcohort at risk at its age.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxSubcohort

/-! ## On a line -/

section line
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {F : E → ℝ}

/-- A function whose second derivative along every line is at most 0 is concave. -/
lemma concave_of_lines (h : ∀ x d : E, ∃ f1 f2 : ℝ → ℝ, ∀ t : ℝ,
    HasDerivAt (fun t : ℝ => F (x + t • d)) (f1 t) t ∧ HasDerivAt f1 (f2 t) t ∧ f2 t ≤ 0) : ConcaveOn ℝ univ F := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  obtain ⟨f1, f2, hf⟩ := h x (y - x)
  have h1 : Antitone f1 := antitone_of_hasDerivAt_nonpos (fun t => (hf t).2.1) fun t => (hf t).2.2
  have h2 : ConcaveOn ℝ univ fun t : ℝ => F (x + t • (y - x)) := by
    refine AntitoneOn.concaveOn_of_deriv convex_univ (fun t _ => (hf t).1.continuousAt.continuousWithinAt)
      (fun t _ => (hf t).1.differentiableAt.differentiableWithinAt) fun s _ t _ hst => ?_
    rw [(hf s).1.deriv, (hf t).1.deriv]; exact h1 hst
  have h3 := h2.2 (mem_univ 0) (mem_univ 1) ha hb hab
  have h4 : a • x + b • y = x + b • (y - x) := by
    rw [← eq_sub_iff_add_eq] at hab; rw [hab, sub_smul, one_smul, smul_sub]; abel
  rw [h4]; simpa using h3

/-- A second derivative below 0: strictly concave on the line. -/
lemma strict_of_line {x d : E} {f1 f2 : ℝ → ℝ} (hf : ∀ t : ℝ,
    HasDerivAt (fun t : ℝ => F (x + t • d)) (f1 t) t ∧ HasDerivAt f1 (f2 t) t ∧ f2 t < 0) :
    StrictConcaveOn ℝ univ fun t : ℝ => F (x + t • d) := by
  have h1 : StrictAnti f1 := strictAnti_of_deriv_neg fun t => by rw [(hf t).2.1.deriv]; exact (hf t).2.2
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun t _ => (hf t).1.continuousAt.continuousWithinAt) ?_
  rw [interior_univ]
  intro s _ t _ hst
  rw [(hf s).1.deriv, (hf t).1.deriv]; exact h1 hst

/-- A strictly concave function on the line that never falls rises everywhere. -/
lemma rises_of_strict {g : ℝ → ℝ} (hs : StrictConcaveOn ℝ univ g) (hm : Monotone g) : StrictMono g := by
  refine hm.strictMono_of_injective fun s t hst => ?_
  by_contra hne
  wlog hlt : s < t generalizing s t
  · exact this t s hst.symm (Ne.symm hne) (lt_of_le_of_ne (not_lt.mp hlt) (Ne.symm hne))
  have h1 := hs.2 (mem_univ s) (mem_univ t) hne (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have h2 := hm (show (1 / 2 : ℝ) • s + (1 / 2 : ℝ) • t ≤ t by simp only [smul_eq_mul]; linarith)
  simp only [smul_eq_mul] at h1 h2
  linarith

end line

/-! ## The pseudo-likelihood -/

variable {ι κ : Type*} [DecidableEq ι] [Fintype κ] {p : ℕ}

/-- The cases, each with the subcohort at risk at its age, which is not empty, and weights above 0 for these. A case can be
from outside. -/
structure Compared (ι κ : Type*) (p : ℕ) where
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- the case -/
  who : κ → ι
  /-- the subcohort at risk at its age -/
  Q : κ → Finset ι
  /-- the weights in the sum -/
  a : κ → ι → ℝ
  some : ∀ k, (Q k).Nonempty
  a_pos : ∀ k, ∀ i ∈ Q k, 0 < a k i

variable (s : Compared ι κ p)

/-- The log pseudo-likelihood `∑ (η i - log ∑_{Q i} a e^η)`. -/
noncomputable def pseudo (b : Fin p → ℝ) : ℝ :=
  ∑ k, (s.z (s.who k) ⬝ᵥ b - log (∑ i ∈ s.Q k, s.a k i * exp (s.z i ⬝ᵥ b)))

/-- The page's `A(d) = ∑ (v i - max_{Q i} v)`. -/
noncomputable def lead (d : Fin p → ℝ) : ℝ := ∑ k, (s.z (s.who k) ⬝ᵥ d - (s.Q k).sup' (s.some k) fun i => s.z i ⬝ᵥ d)

/-- `v` is one number on each `Q i`. -/
def Flat (d : Fin p → ℝ) : Prop := ∀ k, ∀ i ∈ s.Q k, ∀ j ∈ s.Q k, s.z i ⬝ᵥ d = s.z j ⬝ᵥ d

/-- The page's `L`: `A(d) = 0` and `v` is one number on each `Q i`. -/
def Still (d : Fin p → ℝ) : Prop := lead s d = 0 ∧ Flat s d

/-- a term of the sum in the form of `CoxLogSum.lean` -/
noncomputable def part (k : κ) : (Fin p → ℝ) → ℝ :=
  logSumTerm (lp (s.z (s.who k))) (fun _ : Unit => 1) (fun _ => s.a k) (fun i => lp (s.z i)) (s.Q k)

variable {s}

lemma pseudo_eq : pseudo s = fun b => ∑ k, part s k b := by
  funext b
  refine Finset.sum_congr rfl fun k _ => ?_
  simp [part, logSumTerm, logSum, lp_apply]

omit [Fintype κ] in
lemma part_slope (k : κ) (d : Fin p → ℝ) :
    endSlope (lp (s.z (s.who k))) (fun _ : Unit => 1) (fun i => lp (s.z i)) (s.Q k) (s.some k) d =
      s.z (s.who k) ⬝ᵥ d - (s.Q k).sup' (s.some k) fun i => s.z i ⬝ᵥ d := by simp [endSlope, lp_apply]

omit [Fintype κ] in
lemma flat_iff {d : Fin p → ℝ} : Flat s d ↔ ∀ k, d ∈ levelOn (fun i => lp (s.z i)) (s.Q k) :=
  forall_congr' fun k => by
    show _ ↔ ∀ i ∈ s.Q k, ∀ j ∈ s.Q k, lp (s.z i) d = lp (s.z j) d
    simp only [lp_apply]

/-- as time goes along `d` it gains at least `t A(d)` -/
lemma pseudo_ge (y d : Fin p → ℝ) {t : ℝ} (ht : 0 ≤ t) : pseudo s y + t * lead s d ≤ pseudo s (y + t • d) := by
  rw [pseudo_eq, lead, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [← part_slope]
  exact logSumTerm_ge (s.some k) (fun _ => zero_le_one) (fun _ => s.a_pos k) y d ht

/-- and at most a constant more -/
lemma pseudo_le (y d : Fin p → ℝ) : ∃ C, ∀ t : ℝ, pseudo s (y + t • d) ≤ C + t * lead s d := by
  choose C hC using fun k => logSumTerm_le (lin := lp (s.z (s.who k))) (φ := fun i => lp (s.z i)) (s.some k)
    (c := fun _ : Unit => (1 : ℝ)) (fun _ => zero_le_one) (a := fun _ => s.a k) (fun _ => s.a_pos k) y d
  refine ⟨∑ k, C k, fun t => ?_⟩
  rw [pseudo_eq, lead, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [← part_slope]; exact hC k t

lemma pseudo_flat {d : Fin p → ℝ} (hd : Flat s d) (y : Fin p → ℝ) : pseudo s (y + d) = pseudo s y + lead s d := by
  rw [pseudo_eq, lead, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← part_slope]
  exact logSumTerm_level (s.some k) (fun _ => s.a_pos k) (flat_iff.mp hd k) y

/-- Along a line: the slopes. The second one is 0 everywhere if `v` is one number on each `Q i`, and below 0 everywhere if not. -/
lemma pseudo_line (y d : Fin p → ℝ) : ∃ f1 f2 : ℝ → ℝ, ∀ t : ℝ, HasDerivAt (fun t : ℝ => pseudo s (y + t • d)) (f1 t) t ∧
    HasDerivAt f1 (f2 t) t ∧ f2 t ≤ 0 ∧ (¬Flat s d → f2 t < 0) := by
  have h := fun k (t : ℝ) => logSumTerm_deriv (lin := lp (s.z (s.who k))) (φ := fun i => lp (s.z i)) (s.some k)
    (c := fun _ : Unit => (1 : ℝ)) (a := fun _ => s.a k) (fun _ => s.a_pos k) y d t
  have hv := fun k (t : ℝ) => var_nonneg (s.some k) (s.a_pos k) (fun i => lp (s.z i) y + t * lp (s.z i) d) fun i => lp (s.z i) d
  refine ⟨_, _, fun t => ⟨?_, HasDerivAt.fun_sum (u := Finset.univ) fun k _ => (h k t).2, ?_, fun hd => ?_⟩⟩
  · rw [pseudo_eq]; exact HasDerivAt.fun_sum fun k _ => (h k t).1
  · exact Finset.sum_nonpos fun k _ => by simpa using hv k t
  · rw [flat_iff] at hd
    push Not at hd
    obtain ⟨k, hk⟩ := hd
    refine Finset.sum_neg' (fun k _ => by simpa using hv k t) ⟨k, Finset.mem_univ k, ?_⟩
    simpa using var_pos (s.some k) (s.a_pos k) (fun i => lp (s.z i) y + t * lp (s.z i) d) hk

lemma pseudo_concave : ConcaveOn ℝ univ (pseudo s) := concave_of_lines fun x d => by
  obtain ⟨f1, f2, hf⟩ := pseudo_line (s := s) x d
  exact ⟨f1, f2, fun t => ⟨(hf t).1, (hf t).2.1, (hf t).2.2.1⟩⟩

lemma pseudo_strict {d : Fin p → ℝ} (hd : ¬Flat s d) (y : Fin p → ℝ) :
    StrictConcaveOn ℝ univ fun t : ℝ => pseudo s (y + t • d) := by
  obtain ⟨f1, f2, hf⟩ := pseudo_line (s := s) y d
  exact strict_of_line fun t => ⟨(hf t).1, (hf t).2.1, (hf t).2.2.2 hd⟩

lemma pseudo_cont : Continuous (pseudo s) := by
  rw [pseudo_eq]
  exact continuous_finsetSum _ fun k _ => logSumTerm_cont (s.some k) fun _ => s.a_pos k

/-- "`L` is a linear space, as `A` is linear where `v` is one number on each `Q i`" -/
lemma still_space : ∃ L : Submodule ℝ (Fin p → ℝ), ∀ d, d ∈ L ↔ Still s d := by
  choose q hq using s.some
  refine ⟨(⨅ k, levelOn (fun i => lp (s.z i)) (s.Q k)) ⊓
    LinearMap.ker ((∑ k, (lp (s.z (s.who k)) - lp (s.z (q k))) : (Fin p → ℝ) →L[ℝ] ℝ) : (Fin p → ℝ) →ₗ[ℝ] ℝ), fun d => ?_⟩
  rw [Submodule.mem_inf, Submodule.mem_iInf, ← flat_iff, LinearMap.mem_ker, Still, and_comm]
  refine and_congr_left fun hd => ?_
  have h1 : lead s d = ∑ k, (s.z (s.who k) ⬝ᵥ d - s.z (q k) ⬝ᵥ d) := Finset.sum_congr rfl fun k _ => by
    congr 1
    exact le_antisymm (Finset.sup'_le _ _ fun i hi => (hd k i hi _ (hq k)).le)
      (Finset.le_sup' (fun i => s.z i ⬝ᵥ d) (hq k))
  rw [h1]; simp [lp_apply]

/-- where `A(d) ≥ 0` and `d` is not in `L`, the pseudo-likelihood rises for ever -/
lemma pseudo_runs {d : Fin p → ℝ} (h0 : 0 ≤ lead s d) (hd : ¬Still s d) (y : Fin p → ℝ) :
    StrictMono fun t : ℝ => pseudo s (y + t • d) := by
  have hstep : ∀ a b : ℝ, a ≤ b → pseudo s (y + a • d) + (b - a) * lead s d ≤ pseudo s (y + b • d) := fun a b hab => by
    have h := pseudo_ge (s := s) (y + a • d) d (sub_nonneg.mpr hab)
    have h1 : y + a • d + (b - a) • d = y + b • d := by rw [sub_smul]; abel
    rwa [h1] at h
  by_cases hf : Flat s d
  · have h1 : 0 < lead s d := lt_of_le_of_ne h0 fun h => hd ⟨h.symm, hf⟩
    intro a b hab
    have h2 := hstep a b hab.le
    have h3 := mul_pos (sub_pos.mpr hab) h1
    show pseudo s (y + a • d) < pseudo s (y + b • d)
    linarith
  · refine rises_of_strict (pseudo_strict hf y) fun a b hab => ?_
    have h2 := hstep a b hab
    have h3 := mul_nonneg (sub_nonneg.mpr hab) h0
    show pseudo s (y + a • d) ≤ pseudo s (y + b • d)
    linarith

/-- **Theorem 5** of cox.rst, with `0 ≤ A(d)` for "never falls": there is a best answer exactly if `A(d) < 0` for every `d` that
is not in `L`; the best answers are one of them plus all of `L`; and along a `d` with `A(d) ≥ 0` that is not in `L` the
pseudo-likelihood rises for ever, from any coefficients. -/
theorem subcohort_answers : Answers (pseudo s) (Still s) fun d => 0 ≤ lead s d := by
  have hall : ∀ b, Best (pseudo s) b → ∀ y, Best (pseudo s) y ↔ Still s (y - b) := by
    intro b hb y
    constructor
    · intro hy
      have he : pseudo s y = pseudo s b := le_antisymm (hb y) (hy b)
      by_contra hn
      by_cases hf : Flat s (y - b)
      · have h1 := pseudo_flat hf b
        rw [add_sub_cancel, he] at h1
        exact hn ⟨by linarith, hf⟩
      · have h1 := (pseudo_strict hf b).2 (mem_univ 0) (mem_univ 1) zero_ne_one (by norm_num : (0 : ℝ) < 1 / 2)
          (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
        simp only [zero_smul, add_zero, one_smul, add_sub_cancel, he, smul_eq_mul] at h1
        have h2 := hb (b + (1 / 2 * 0 + 1 / 2 * 1 : ℝ) • (y - b))
        linarith
    · intro hs v
      have h1 := pseudo_flat hs.2 b
      rw [add_sub_cancel, hs.1, add_zero] at h1
      rw [h1]; exact hb v
  have hruns : ∀ d, 0 ≤ lead s d → ¬Still s d →
      (¬∃ b, Best (pseudo s) b) ∧ ∀ y, StrictMono fun t : ℝ => pseudo s (y + t • d) := by
    refine fun d h0 hd => ⟨?_, pseudo_runs h0 hd⟩
    rintro ⟨b, hb⟩
    have h1 := pseudo_runs h0 hd b (zero_lt_one' ℝ)
    simp only [zero_smul, add_zero] at h1
    exact absurd (hb _) (not_le.mpr h1)
  obtain ⟨L, hL⟩ := still_space (s := s)
  refine ⟨⟨fun hex d h0 => ?_, fun h => ?_⟩, hall, fun ⟨b, hb⟩ => ⟨fun hu d hd => ?_, fun h => ⟨b, hb, fun y hy => ?_⟩⟩, hruns⟩
  · by_contra hn; exact (hruns d h0 hn).1 hex
  · refine exists_highest pseudo_concave pseudo_cont L (fun d hd x => ?_) fun d hd => ?_
    · have h1 := (hL d).mp hd
      rw [pseudo_flat h1.2, h1.1, add_zero]
    · have h1 : lead s d < 0 := not_le.mp fun h0 => hd ((hL d).mpr (h d h0))
      obtain ⟨C, hC⟩ := pseudo_le (s := s) 0 d
      exact tendsto_atBot_mono hC (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg h1))
  · have h1 : Best (pseudo s) (b + d) := (hall b hb _).mpr (by rwa [add_sub_cancel_left])
    have h2 := hu.unique h1 hb
    simpa using h2
  · exact sub_eq_zero.mp (h _ ((hall b hb y).mp hy))

/-- **Theorem 5** of cox.rst in the page's words. -/
theorem subcohort_best_iff : (∃ b, Best (pseudo s) b) ↔ ∀ d, ¬Still s d → lead s d < 0 := by
  rw [subcohort_answers.some_iff]
  exact forall_congr' fun d => ⟨fun h hn => not_le.mp fun h0 => hn (h h0), fun h h0 => by
    by_contra hn; exact absurd h0 (not_le.mpr (h hn))⟩

/-- **Theorem 5** of cox.rst, its proof: along `d` the pseudo-likelihood goes to `+∞` if `A(d) > 0`, and to `-∞` if `A(d) < 0`. -/
theorem subcohort_ends (y d : Fin p → ℝ) : (0 < lead s d → Tendsto (fun t : ℝ => pseudo s (y + t • d)) atTop atTop) ∧
    (lead s d < 0 → Tendsto (fun t : ℝ => pseudo s (y + t • d)) atTop atBot) := by
  constructor
  · intro h
    refine tendsto_atTop_mono' atTop ?_ (tendsto_atTop_add_const_left _ (pseudo s y) (tendsto_id.atTop_mul_const h))
    filter_upwards [eventually_ge_atTop 0] with t ht
    exact pseudo_ge y d ht
  · intro h
    obtain ⟨C, hC⟩ := pseudo_le (s := s) y d
    exact tendsto_atBot_mono hC (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg h))

/-- "That no case is below the highest of its `Q i`, and something is not level, is enough for there to be no best answer." -/
theorem subcohort_enough {d : Fin p → ℝ} (h : ∀ k, ∀ i ∈ s.Q k, s.z i ⬝ᵥ d ≤ s.z (s.who k) ⬝ᵥ d) (hn : ¬Still s d) :
    ¬∃ b, Best (pseudo s) b :=
  (subcohort_answers.runs d (Finset.sum_nonneg fun k _ => sub_nonneg.mpr (Finset.sup'_le _ _ (h k))) hn).1

/-! ## What the code asks -/

/-- the sum that the code makes as large as it can: with the plain mean over `Q i` for the highest -/
noncomputable def leadOfMean (s : Compared ι κ p) (d : Fin p → ℝ) : ℝ :=
  ∑ k, (s.z (s.who k) ⬝ᵥ d - (∑ i ∈ s.Q k, s.z i ⬝ᵥ d) / (s.Q k).card)

/-- "Of the directions with `A(d) ≥ 0`, those with `s(d) > 0` are therefore exactly those outside `L`." -/
theorem subcohort_code {d : Fin p → ℝ} (h0 : 0 ≤ lead s d) : 0 < leadOfMean s d ↔ ¬Still s d := by
  have hcard : ∀ k, (0 : ℝ) < (s.Q k).card := fun k => by exact_mod_cast (s.some k).card_pos
  set M := fun k => (s.Q k).sup' (s.some k) fun i => s.z i ⬝ᵥ d with hM
  have hle : ∀ k, ∀ i ∈ s.Q k, s.z i ⬝ᵥ d ≤ M k := fun k i hi => Finset.le_sup' (fun i => s.z i ⬝ᵥ d) hi
  have h1 : ∀ k, (∑ i ∈ s.Q k, s.z i ⬝ᵥ d) / (s.Q k).card ≤ M k := fun k => by
    rw [div_le_iff₀ (hcard k), mul_comm, ← nsmul_eq_mul]
    exact Finset.sum_le_card_nsmul _ _ _ (hle k)
  have h2 : lead s d ≤ leadOfMean s d := Finset.sum_le_sum fun k _ => sub_le_sub_left (h1 k) _
  constructor
  · rintro hpos ⟨hz, hf⟩
    have h3 : leadOfMean s d = lead s d := Finset.sum_congr rfl fun k _ => by
      obtain ⟨j, hj⟩ := s.some k
      have h4 : M k = s.z j ⬝ᵥ d := le_antisymm (Finset.sup'_le _ _ fun i hi => (hf k i hi j hj).le) (hle k j hj)
      have h5 : ∑ i ∈ s.Q k, s.z i ⬝ᵥ d = (s.Q k).card * (s.z j ⬝ᵥ d) := by
        rw [← nsmul_eq_mul, ← Finset.sum_const]; exact Finset.sum_congr rfl fun i hi => hf k i hi j hj
      show _ - _ = _ - M k
      rw [h5, h4, mul_div_cancel_left₀ _ (hcard k).ne']
    linarith
  · intro hn
    rcases h0.eq_or_lt with hz | hz
    · have hf : ¬Flat s d := fun hf => hn ⟨hz.symm, hf⟩
      unfold Flat at hf
      push Not at hf
      obtain ⟨k, i, hi, j, hj, hij⟩ := hf
      refine h0.trans_lt (Finset.sum_lt_sum (fun k _ => sub_le_sub_left (h1 k) _) ⟨k, Finset.mem_univ k, ?_⟩)
      refine sub_lt_sub_left ?_ _
      rw [div_lt_iff₀ (hcard k), mul_comm, ← nsmul_eq_mul, ← Finset.sum_const]
      refine Finset.sum_lt_sum (hle k) ?_
      by_contra hcon
      push Not at hcon
      exact hij ((le_antisymm (hle k i hi) (hcon i hi)).trans (le_antisymm (hle k j hj) (hcon j hj)).symm)
    · linarith

/-! ## Eight units -/

/-- the ages of the page's eight units, of which the first five are the subcohort -/
def eightAge : Fin 8 → ℕ := ![4, 7, 2, 8, 1, 6, 3, 5]

/-- their covariate -/
def eightCov : Fin 8 → ℕ := ![0, 2, 2, 2, 0, 2, 3, 3]

/-- The six that failed are the last six, `k + 2`; each is compared with the units of the subcohort that are at risk at its age. -/
def eight : Compared (Fin 8) (Fin 6) 1 where
  z i := ![(eightCov i : ℝ)]
  who k := k.natAdd 2
  Q k := Finset.univ.filter fun i => i.1 < 5 ∧ eightAge (k.natAdd 2) ≤ eightAge i
  a _ _ := 1
  some := by decide
  a_pos _ _ _ := one_pos

/-- the last row of the page's table -/
theorem subcohort_eight_row (k : Fin 6) : eight.z (eight.who k) ⬝ᵥ ![1] -
    (eight.Q k).sup' (eight.some k) (fun i => eight.z i ⬝ᵥ ![1]) = (![0, 0, -2, 0, 1, 1] : Fin 6 → ℝ) k := by
  have hz : ∀ i, eight.z i ⬝ᵥ ![1] = eightCov i := fun i => by simp [eight, dotProduct]
  have hmax : ∀ k : Fin 6, (∃ i ∈ eight.Q k, eightCov i = 2) ∧ ∀ i ∈ eight.Q k, eightCov i ≤ 2 := by decide
  have h1 : (eight.Q k).sup' (eight.some k) (fun i => eight.z i ⬝ᵥ ![1]) = 2 := by
    obtain ⟨⟨i, hi, h2⟩, h3⟩ := hmax k
    refine le_antisymm (Finset.sup'_le _ _ fun i hi => ?_) ?_
    · rw [hz]; exact_mod_cast h3 i hi
    · have := Finset.le_sup' (fun i => eight.z i ⬝ᵥ ![1]) hi
      refine le_trans (le_of_eq ?_) this
      show _ = eight.z i ⬝ᵥ ![1]
      rw [hz, h2]; norm_num
  rw [h1, hz]
  fin_cases k <;> simp [eight, eightCov] <;> norm_num

/-- "The last row adds up to 0, so the likelihood rises for ever, though one case is below three units of the subcohort." -/
theorem subcohort_eight : lead eight ![1] = 0 ∧ (¬∃ b, Best (pseudo eight) b) ∧
    (∀ y, StrictMono fun t : ℝ => pseudo eight (y + t • ![1])) ∧
    ((eight.Q 2).filter fun i => eightCov (eight.who 2) < eightCov i).card = 3 := by
  have h1 : lead eight ![1] = 0 := by
    rw [lead, Finset.sum_congr rfl fun k _ => subcohort_eight_row k]
    simp [Fin.sum_univ_succ]
    norm_num
  have h2 : ¬Still eight ![1] := fun h => by
    have h3 := h.2 2 0 (by decide) 1 (by decide)
    simp [eight, eightCov, dotProduct] at h3
  exact ⟨h1, (subcohort_answers.runs _ h1.ge h2).1, (subcohort_answers.runs _ h1.ge h2).2, by decide⟩

end Surpyval.CoxSubcohort

#print axioms Surpyval.CoxSubcohort.subcohort_answers
#print axioms Surpyval.CoxSubcohort.subcohort_best_iff
#print axioms Surpyval.CoxSubcohort.subcohort_ends
#print axioms Surpyval.CoxSubcohort.subcohort_enough
#print axioms Surpyval.CoxSubcohort.subcohort_code
#print axioms Surpyval.CoxSubcohort.subcohort_eight_row
#print axioms Surpyval.CoxSubcohort.subcohort_eight
