import SurpyvalProofs.DegradationPositiveEnds
import SurpyvalProofs.DegradationPositiveTwo

/-!
# Destructive degradation at three times: the short rule

What Theorem 26 of `degradation_joint.rst` says in plain words: with three times in all, and readings at the first or the last of
them that are all known only to be at most a value, leave those out, take the best value at each of the other two times by itself,
with one shape for both, and look at the line through the two at the time left out.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositiveRule

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationPositive Surpyval.DegradationPositiveSide Surpyval.DegradationPositiveEnds Surpyval.DegradationPositiveTwo

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading} {T : ℝ}

/-- The log-likelihood of the rows at other times than `T` alone. -/
noncomputable def restLik (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T : ℝ) (θ : ℝ × ℝ × ℝ) : ℝ :=
  ∑ i ∈ others φ T, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)

/-- `θ` is the best line for these rows, wherever it is at `T`: with two other times its values there are the best ones at each by
itself, with one shape for both. -/
def RestBest (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T : ℝ) (θ : ℝ × ℝ × ℝ) : Prop :=
  Highest (restLik F g φ y know T) {θ | (∀ i ∈ others φ T, 0 < pathAt φ θ i) ∧ 0 < θ.2.2} θ

/-- The same as a sum over a set of rows of its own. -/
lemma restLik_eq (θ : ℝ × ℝ × ℝ) : restLik F g φ y know T θ
    = posLik F g (fun i : {i // φ i ≠ T} => φ i) (fun i => y i) (fun i => know i) θ := by
  unfold restLik posLik
  exact Finset.sum_subtype _ (fun _ => mem_others) _

lemma rest_paths (θ : ℝ × ℝ × ℝ) : ((∀ i ∈ others φ T, 0 < pathAt φ θ i) ∧ 0 < θ.2.2)
    ↔ θ ∈ Paths fun i : {i // φ i ≠ T} => φ i :=
  ⟨fun h => ⟨fun i => h.1 i (mem_others.2 i.2), h.2⟩, fun h => ⟨fun i hi => h.1 ⟨i, mem_others.1 hi⟩, h.2⟩⟩

/-- There is one such line only. -/
lemma restBest_unique (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, φ i ≠ T ∧ know i = .exact)
    {S R : ℝ} (hSR : S ≠ R) (hS : ∃ i, φ i = S) (hR : ∃ i, φ i = R) (hST : S ≠ T) (hRT : R ≠ T)
    (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) {θ θ' : ℝ × ℝ × ℝ} (h1 : RestBest F g φ y know T θ)
    (h2 : RestBest F g φ y know T θ') : θ = θ' := by
  have hopen : IsOpen (Paths fun i : {i // φ i ≠ T} => φ i) := by
    have e : (Paths fun i : {i // φ i ≠ T} => φ i)
        = (⋂ i : {i // φ i ≠ T}, {θ : ℝ × ℝ × ℝ | 0 < θ.1 + θ.2.1 * φ i}) ∩ {θ | 0 < θ.2.2} := by
      ext θ
      simp only [Paths, pathAt, mem_inter_iff, mem_iInter]
      rfl
    rw [e]
    exact (isOpen_iInter_of_finite fun i => isOpen_lt continuous_const (by fun_prop)).inter
      (isOpen_lt continuous_const (by fun_prop))
  have peak : ∀ {θ : ℝ × ℝ × ℝ}, RestBest F g φ y know T θ →
      θ ∈ Paths (fun i : {i // φ i ≠ T} => φ i) ∧
        IsLocalMax (posLik F g (fun i : {i // φ i ≠ T} => φ i) (fun i => y i) (fun i => know i)) θ := by
    intro θ hθ
    have hm := (rest_paths θ).1 hθ.1
    refine ⟨hm, ?_⟩
    filter_upwards [hopen.mem_nhds hm] with θ' hθ'
    rw [← restLik_eq, ← restLik_eq]
    exact hθ.2 θ' ((rest_paths θ').2 hθ')
  obtain ⟨i₀, hi₀, hk⟩ := he
  obtain ⟨iS, hiS⟩ := hS
  obtain ⟨iR, hiR⟩ := hR
  exact positive_two_one_peak (φ := fun i : {i // φ i ≠ T} => φ i) (y := fun i => y i) (know := fun i => know i) h hs
    (fun i => hy i) ⟨⟨i₀, hi₀⟩, hk⟩ hSR ⟨⟨iS, by rw [hiS]; exact hST⟩, hiS⟩
    ⟨⟨iR, by rw [hiR]; exact hRT⟩, hiR⟩ (fun i => (h3 i).resolve_left i.2) (peak h1).1 (peak h2).1 (peak h1).2 (peak h2).2

section Three

variable {S R m b : ℝ} {θ : ℝ × ℝ × ℝ}

/-- What the line `θ` and the best path that is 0 at `T` say of each other. -/
lemma rest_side (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T)
    (he : ∃ i, φ i ≠ T ∧ know i = .exact) (hbest : IsSideBest F g φ y know T m b)
    (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T)) (hS : ∃ i, φ i = S) (hR : ∃ i, φ i = R)
    (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (hθ : RestBest F g φ y know T θ) :
    sideLik F g φ y know T m b ≤ restLik F g φ y know T θ ∧
      (restLik F g φ y know T θ ≤ sideLik F g φ y know T m b → θ.1 + θ.2.1 * T = 0) ∧
      (0 < θ.1 + θ.2.1 * T → 0 < slopesAt F g ψ φ y know T m b R) ∧
      (θ.1 + θ.2.1 * T < 0 → slopesAt F g ψ φ y know T m b R ≤ 0) := by
  have hST : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hRT : R ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hSR : S ≠ R := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  -- the path that is 0 at `T` as a line
  obtain ⟨way, hw1, hw2, -⟩ := lifted hT hbest.1 hbest.2.1
  have hw1' : ∀ i, pathAt φ (way 0) i = m * |φ i - T| := fun i => by rw [hw1, add_zero]
  have hlik : restLik F g φ y know T (way 0) = sideLik F g φ y know T m b :=
    Finset.sum_congr rfl fun i _ => by rw [hw1', hw2]
  have hmem : (∀ i ∈ others φ T, 0 < pathAt φ (way 0) i) ∧ 0 < (way 0).2.2 :=
    ⟨fun i hi => by rw [hw1']; exact mul_pos hbest.1 (far_pos (mem_others.1 hi)), by rw [hw2]; exact hbest.2.1⟩
  have hge : sideLik F g φ y know T m b ≤ restLik F g φ y know T θ := by rw [← hlik]; exact hθ.2 _ hmem
  -- where the two are as good they are one line
  have hsame : restLik F g φ y know T θ ≤ sideLik F g φ y know T m b → θ.1 + θ.2.1 * T = 0 := by
    intro hle
    have h1 : RestBest F g φ y know T (way 0) := ⟨hmem, fun θ' hθ' => by rw [hlik]; exact (hθ.2 θ' hθ').trans hle⟩
    have h2 := restBest_unique h hs hy he hSR hS hR hST hRT h3 hθ h1
    obtain ⟨e, he'⟩ := hT.1
    have h4 := hw1' e
    rw [he', sub_self, abs_zero, mul_zero] at h4
    simp only [pathAt, he'] at h4
    rw [h2]; exact h4
  have htan := side_tangent h hs hy hbest hST hRT hSR h3 hθ.1.1 hθ.1.2
  have htan : restLik F g φ y know T θ ≤ _ := htan
  obtain ⟨iS, hiS⟩ := id hS
  obtain ⟨iR, hiR⟩ := id hR
  have hαS : 0 < θ.1 + θ.2.1 * S := by
    have := hθ.1.1 iS (mem_others.2 (by rw [hiS]; exact hST)); simpa only [pathAt, hiS] using this
  have hαR : 0 < θ.1 + θ.2.1 * R := by
    have := hθ.1.1 iR (mem_others.2 (by rw [hiR]; exact hRT)); simpa only [pathAt, hiR] using this
  have hdS : 0 < |S - T| := abs_pos.2 (sub_ne_zero.2 hST)
  have hdR : 0 < |R - T| := abs_pos.2 (sub_ne_zero.2 hRT)
  have hb' : 0 < θ.2.2 := hθ.1.2
  refine ⟨hge, hsame, fun hv => ?_, fun hv => ?_⟩
  · by_contra hcon
    push Not at hcon
    have h8 : |S - T| * (θ.1 + θ.2.1 * R) ≤ |R - T| * (θ.1 + θ.2.1 * S) := by
      rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
      · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; nlinarith
      · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; nlinarith
    have h9 := log_le_log (mul_pos hdS hαR) h8
    rw [log_mul hdS.ne' hαR.ne', log_mul hdR.ne' hαS.ne'] at h9
    have h10 : θ.2.2 * (slopesAt F g ψ φ y know T m b R * ((log |R - T| - log (θ.1 + θ.2.1 * R))
        - (log |S - T| - log (θ.1 + θ.2.1 * S)))) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hb'.le (mul_nonpos_of_nonpos_of_nonneg hcon (by linarith))
    exact hv.ne' (hsame (by linarith))
  · by_contra hcon
    push Not at hcon
    have h8 : |R - T| * (θ.1 + θ.2.1 * S) ≤ |S - T| * (θ.1 + θ.2.1 * R) := by
      rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
      · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; nlinarith
      · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; nlinarith
    have h9 := log_le_log (mul_pos hdR hαS) h8
    rw [log_mul hdS.ne' hαR.ne', log_mul hdR.ne' hαS.ne'] at h9
    have h10 : θ.2.2 * (slopesAt F g ψ φ y know T m b R * ((log |R - T| - log (θ.1 + θ.2.1 * R))
        - (log |S - T| - log (θ.1 + θ.2.1 * S)))) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hb'.le (mul_nonpos_of_nonneg_of_nonpos hcon.le (by linarith))
    exact hv.ne (hsame (by linarith))

/-- `D_T` has the sign of the slopes at the further time. -/
lemma endSlope_sign (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hbest : IsSideBest F g φ y know T m b)
    (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T)) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) :
    ∃ c : ℝ, 0 < c ∧ endSlope F g ψ φ y know T m b = c * slopesAt F g ψ φ y know T m b R := by
  have hST : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hRT : R ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hSR : S ≠ R := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hdS : 0 < |S - T| := abs_pos.2 (sub_ne_zero.2 hST)
  have hlt : |S - T| < |R - T| := by
    rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
    · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; linarith
    · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; linarith
  have hm := hbest.1
  have hb := hbest.2.1
  refine ⟨b * (1 / (m * |S - T|) - 1 / (m * |R - T|)), mul_pos hb (sub_pos.2 ?_), ?_⟩
  · exact one_div_lt_one_div_of_lt (mul_pos hm hdS) (mul_lt_mul_of_pos_left hlt hm)
  · rw [(endSlope_three h hy hbest hST hRT hSR h3).2]; ring

/-- Where the line is 0 or below at `T` there is no best answer, for a Weibull or a LogLogistic response. -/
theorem positive_three_rule_none (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T)
    (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know) (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T))
    (hS : ∃ i, φ i = S) (hR : ∃ i, φ i = R) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (hθ : RestBest F g φ y know T θ)
    (hv : θ.1 + θ.2.1 * T ≤ 0) : ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  obtain ⟨m, b, hbest, -⟩ := positive_side_best h hs hy hT he hna
  obtain ⟨i₀, hi₀⟩ := he
  have hiT : φ i₀ ≠ T := fun h => by have := hT.2.2 i₀ h; rw [hi₀] at this; simp at this
  obtain ⟨h1, h2, -, h4⟩ := rest_side h hs hy hT ⟨i₀, hiT, hi₀⟩ hbest hbetween hS hR h3 hθ
  rcases hv.eq_or_lt with hv | hv
  · -- the line is that path: nothing is higher, and the rows at `T` lose
    rintro ⟨θ', hθ'⟩
    have hge := best_ge_side h hy hT hbest.1 hbest.2.1 hθ'
    have hle : restLik F g φ y know T θ ≤ sideLik F g φ y know T m b := by
      have hST : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
      have hRT : R ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
      have hSR : S ≠ R := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
      have htan : restLik F g φ y know T θ ≤ _ := side_tangent h hs hy hbest hST hRT hSR h3 hθ.1.1 hθ.1.2
      refine htan.trans (le_of_eq ?_)
      obtain ⟨iS, hiS⟩ := hS
      have hαS : 0 < θ.1 + θ.2.1 * S := by
        have := hθ.1.1 iS (mem_others.2 (by rw [hiS]; exact hST)); simpa only [pathAt, hiS] using this
      have e1 : θ.1 = -(θ.2.1 * T) := by linarith
      have hB : θ.2.1 ≠ 0 := by rintro h0; rw [e1, h0] at hαS; simp at hαS
      have e2 : ∀ x, x ≠ T → log |x - T| - log (θ.1 + θ.2.1 * x) = -log |θ.2.1| := fun x hx => by
        have e3 : θ.1 + θ.2.1 * x = θ.2.1 * (x - T) := by rw [e1]; ring
        rw [e3, log_mul hB (sub_ne_zero.2 hx), log_abs, log_abs]; ring
      rw [e2 S hST, e2 R hRT]; ring
    have hrest : restLik F g φ y know T θ' ≤ restLik F g φ y know T θ :=
      hθ.2 θ' ⟨fun i _ => hθ'.1.1 i, hθ'.1.2⟩
    obtain ⟨e, he'⟩ := id hT.1
    have hend : ∑ i ∈ atEnd φ T, rowLik F g (y i) (pathAt φ θ' i) θ'.2.2 (know i) < 0 := by
      refine Finset.sum_neg (fun i hi => ?_) ⟨e, mem_atEnd.2 he'⟩
      rw [hT.2.2 i (mem_atEnd.1 hi)]
      exact log_neg (h.F_pos _) (h.F_lt_one _)
    have hsplit : posLik F g φ y know θ' = restLik F g φ y know T θ' + _ := posLik_split θ' T
    linarith
  · obtain ⟨c, hc, e⟩ := endSlope_sign h hy hbest hbetween h3
    refine positive_three_none h hs hy hT hbest hbetween h3 ?_
    rw [e]; exact mul_nonpos_of_nonneg_of_nonpos hc.le (h4 hv)

/-- Where these rows have a best line the other end is no open end: a lower value there would be better. -/
lemma other_end (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T))
    (hR : ∃ i, φ i = R) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (hθ : RestBest F g φ y know T θ) : ¬OpenEnd φ know R := by
  intro hO
  have hST : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hRT : R ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hSR : R - S ≠ 0 := sub_ne_zero.2 (by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith)
  obtain ⟨iR, hiR⟩ := hR
  have hαR : 0 < θ.1 + θ.2.1 * R := by
    have := hθ.1.1 iR (mem_others.2 (by rw [hiR]; exact hRT)); simpa only [pathAt, hiR] using this
  -- half the value at `R`, the same at `S`
  let B := θ.2.1 - (θ.1 + θ.2.1 * R) / 2 / (R - S)
  let θ' : ℝ × ℝ × ℝ := (θ.1 + θ.2.1 * S - B * S, B, θ.2.2)
  have hS' : θ'.1 + θ'.2.1 * S = θ.1 + θ.2.1 * S := by simp only [θ']; ring
  have hR' : θ'.1 + θ'.2.1 * R = (θ.1 + θ.2.1 * R) / 2 := by simp only [θ', B]; field_simp; ring
  have hrow : ∀ i ∈ others φ T, (φ i = S ∧ pathAt φ θ' i = pathAt φ θ i) ∨
      (φ i = R ∧ pathAt φ θ' i = pathAt φ θ i / 2) := fun i hi => by
    rcases (h3 i).resolve_left (mem_others.1 hi) with e | e
    · left; exact ⟨e, by simp only [pathAt, e]; exact hS'⟩
    · right; exact ⟨e, by simp only [pathAt, e]; exact hR'⟩
  have hmem : (∀ i ∈ others φ T, 0 < pathAt φ θ' i) ∧ 0 < θ'.2.2 := ⟨fun i hi => by
    have := hθ.1.1 i hi
    rcases hrow i hi with ⟨-, e⟩ | ⟨-, e⟩ <;> rw [e] <;> linarith, hθ.1.2⟩
  have hlow : ∀ i, φ i = R → rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)
      < rowLik F g (y i) (pathAt φ θ i / 2) θ.2.2 (know i) := fun i hi => by
    have hα : 0 < pathAt φ θ i := by simp only [pathAt, hi]; exact hαR
    rw [hO.2.2 i hi]
    refine log_lt_log (h.F_pos _) (h.strictMono (mul_lt_mul_of_pos_left (log_lt_log (div_pos (hy i) hα) ?_) hθ.1.2))
    rw [div_lt_div_iff₀ hα (by linarith)]
    nlinarith [hy i]
  have hlt : restLik F g φ y know T θ < restLik F g φ y know T θ' := by
    refine Finset.sum_lt_sum (fun i hi => ?_) ⟨iR, mem_others.2 (by rw [hiR]; exact hRT), ?_⟩
    · rcases hrow i hi with ⟨-, e⟩ | ⟨e', e⟩
      · rw [e]
      · rw [e]; exact (hlow i e').le
    · rcases hrow iR (mem_others.2 (by rw [hiR]; exact hRT)) with ⟨e', -⟩ | ⟨e', e⟩
      · exact absurd (hiR.symm.trans e') (fun e => hSR (by rw [e]; ring))
      · rw [e]; exact hlow iR e'
  exact absurd (hθ.2 θ' hmem) (not_le.2 hlt)

/-- **Theorem 26, in plain words** of degradation_joint.rst: the short rule for a Weibull response and three times in all, `T` the
first or the last, with readings there that are all known only to be at most a value, and a best line `θ` for the readings at
the other two. There is a best answer if and only if that line is above 0 at `T`. (As in (d), no closed path explains every row
and the path cannot turn freely about the exact readings.) -/
theorem positive_three_rule (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know) (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T)) (hS : ∃ i, φ i = S)
    (hR : ∃ i, φ i = R) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (hθ : RestBest sevF sevG φ y know T θ) :
    (∃ θ, Highest (posLik sevF sevG φ y know) (Paths φ) θ) ↔ 0 < θ.1 + θ.2.1 * T := by
  constructor
  · intro hb
    by_contra hv
    exact positive_three_rule_none sev_law sev_slope_falls hy hT he hna hbetween hS hR h3 hθ (not_lt.1 hv) hb
  · intro hv
    obtain ⟨m, b, hbest, hu⟩ := positive_side_best sev_law sev_slope_falls hy hT he hna
    obtain ⟨i₀, hi₀⟩ := id he
    have hiT : φ i₀ ≠ T := fun h => by have := hT.2.2 i₀ h; rw [hi₀] at this; simp at this
    obtain ⟨-, -, h4, -⟩ := rest_side sev_law sev_slope_falls hy hT ⟨i₀, hiT, hi₀⟩ hbest hbetween hS hR h3 hθ
    obtain ⟨c, hc, e⟩ := endSlope_sign sev_law hy hbest hbetween h3
    refine positive_weibull_if_rises hy he hna hnb hT hbest (fun T' m' b' hT' hb' => ?_) (by rw [e]; exact mul_pos hc (h4 hv))
    have hTT : T' = T := by
      obtain ⟨j, hj⟩ := id hT'.1
      rcases h3 j with e' | e' | e'
      · rw [← hj, e']
      · exfalso
        obtain ⟨jT, hjT⟩ := hT.1
        obtain ⟨jR, hjR⟩ := hR
        rw [hj] at e'
        rcases hT'.2.1 with h5 | h5 <;> have a1 := h5 jT <;> have a2 := h5 jR <;> rw [hjT, e'] at a1 <;>
          rw [hjR, e'] at a2 <;> rcases hbetween with ⟨p, q⟩ | ⟨p, q⟩ <;> linarith
      · rw [hj] at e'
        rw [e'] at hT'
        exact absurd hT' (other_end sev_law hy hbetween hR h3 hθ)
    subst hTT
    obtain ⟨rfl, rfl⟩ := hu m' b' hb'
    exact le_rfl

end Three

end Surpyval.DegradationPositiveRule

#print axioms Surpyval.DegradationPositiveRule.positive_three_rule
#print axioms Surpyval.DegradationPositiveRule.positive_three_rule_none
