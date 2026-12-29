import SurpyvalProofs.FrailtyWays

/-!
# Shared frailty: the rays of the ways

Theorem 23 (b) and (c) of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyWays Surpyval.FrailtyCone

namespace Surpyval.FrailtyRays

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Growing κ ι γ F)

/-- The ways of (b), and 0: they move no shape; in a group with a failure every failure has the largest rate, which
is not below 0, and is 0 if the group has no late entry; in a group with neither no rate is above 0. -/
def Cone (w : κ → ℝ) : Prop :=
  d.IsWay w ∧ (∀ f, d.y (d.at f) ⬝ᵥ w = d.top w (d.group (d.at f)) ∧ 0 ≤ d.top w (d.group (d.at f)) ∧
      ((¬ ∃ i, d.group i = d.group (d.at f) ∧ d.late i) → d.top w (d.group (d.at f)) = 0)) ∧
    ∀ g, (¬ ∃ f, d.group (d.at f) = g) → (¬ ∃ i, d.group i = g ∧ d.late i) → d.top w g ≤ 0

/-- A way that meets the conditions of (a) is in the cone. -/
lemma cone_of_meets {w : κ → ℝ} (hw : d.IsWay w) (h : d.Meets w) : Cone d w := by
  refine ⟨hw, fun f => ⟨h.fail f, h.nonneg f, fun hl => ?_⟩, fun g _ hl => ?_⟩
  · refine le_antisymm (not_lt.mp fun h0 => hl ?_) (h.nonneg f)
    obtain ⟨i, h1, h2, -⟩ := h.late _ h0; exact ⟨i, h1, h2⟩
  · refine not_lt.mp fun h0 => hl ?_
    obtain ⟨i, h1, h2, -⟩ := h.late _ h0; exact ⟨i, h1, h2⟩

/-- The cone in the rates of the atoms. -/
lemma cone_iff (w : κ → ℝ) : Cone d w ↔ d.IsWay w ∧
    (∀ f, (∀ i, d.group i = d.group (d.at f) → d.y i ⬝ᵥ w ≤ d.y (d.at f) ⬝ᵥ w) ∧ 0 ≤ d.y (d.at f) ⬝ᵥ w ∧
      ((¬ ∃ i, d.group i = d.group (d.at f) ∧ d.late i) → d.y (d.at f) ⬝ᵥ w ≤ 0)) ∧
    ∀ i, (¬ ∃ f, d.group (d.at f) = d.group i) → (¬ ∃ j, d.group j = d.group i ∧ d.late j) → d.y i ⬝ᵥ w ≤ 0 := by
  constructor
  · rintro ⟨h1, h2, h3⟩
    refine ⟨h1, fun f => ⟨fun i hi => ?_, ?_, fun hl => ?_⟩, fun i hf hl => ?_⟩
    · rw [(h2 f).1, ← hi]; exact rate_le_top d w i
    · rw [(h2 f).1]; exact (h2 f).2.1
    · rw [(h2 f).1]; exact ((h2 f).2.2 hl).le
    · exact (rate_le_top d w i).trans (h3 _ hf hl)
  · rintro ⟨h1, h2, h3⟩
    have e (f : F) : d.y (d.at f) ⬝ᵥ w = d.top w (d.group (d.at f)) :=
      (top_unique d (h2 f).1 ⟨_, rfl, rfl⟩).symm
    refine ⟨h1, fun f => ⟨e f, ?_, fun hl => ?_⟩, fun g hf hl => ?_⟩
    · rw [← e]; exact (h2 f).2.1
    · rw [← e]; exact le_antisymm ((h2 f).2.2 hl) (h2 f).2.1
    · by_cases hi : ∃ i, d.group i = g
      · obtain ⟨i₀, rfl⟩ := hi
        obtain ⟨i, hi, e⟩ := top_attained d w i₀
        rw [← e]
        refine h3 i ?_ ?_ <;> rw [hi] <;> assumption
      · exact (top_empty d hi w).2.2.le

open Classical in
/-- The linear inequalities of the cone. -/
noncomputable def forms : (F × ι) ⊕ F ⊕ F ⊕ ι ⊕ κ ⊕ κ → κ → ℝ
  | .inl (f, i) => if d.group i = d.group (d.at f) then d.y (d.at f) - d.y i else 0
  | .inr (.inl f) => d.y (d.at f)
  | .inr (.inr (.inl f)) => if ¬ ∃ i, d.group i = d.group (d.at f) ∧ d.late i then -d.y (d.at f) else 0
  | .inr (.inr (.inr (.inl i))) => if (¬ ∃ f, d.group (d.at f) = d.group i) ∧ ¬ ∃ j, d.group j = d.group i ∧ d.late j
      then -d.y i else 0
  | .inr (.inr (.inr (.inr (.inl k)))) => if d.isShape k then Pi.single k 1 else 0
  | .inr (.inr (.inr (.inr (.inr k)))) => if d.isShape k then -Pi.single k 1 else 0

/-- **Theorem 23 (b), the inequalities**, of `frailty.rst`: the ways are given by finitely many linear ones. -/
theorem cone_forms (w : κ → ℝ) : Cone d w ↔ ∀ b, 0 ≤ forms d b ⬝ᵥ w := by
  classical
  rw [cone_iff]
  constructor
  · rintro ⟨h1, h2, h3⟩ b
    rcases b with ⟨f, i⟩ | f | f | i | k | k <;> simp only [forms]
    · split_ifs with h
      · rw [sub_dotProduct, sub_nonneg]; exact (h2 f).1 i h
      · simp
    · exact (h2 f).2.1
    · split_ifs with h
      · simp
      · rw [neg_dotProduct]; exact neg_nonneg.mpr ((h2 f).2.2 h)
    · split_ifs with h
      · rw [neg_dotProduct]; exact neg_nonneg.mpr (h3 i h.1 h.2)
      · simp
    · split_ifs with h
      · simp [h1 k h]
      · simp
    · split_ifs with h
      · simp [h1 k h]
      · simp
  · intro h
    refine ⟨fun k hk => ?_, fun f => ⟨fun i hi => ?_, ?_, fun hl => ?_⟩, fun i hf hl => ?_⟩
    · have a := h (.inr (.inr (.inr (.inr (.inl k)))))
      have b := h (.inr (.inr (.inr (.inr (.inr k)))))
      simp only [forms, hk, ite_true, neg_dotProduct, single_dotProduct, one_mul] at a b
      linarith
    · have a := h (.inl (f, i))
      simp only [forms, hi, ite_true, sub_dotProduct] at a; linarith
    · exact h (.inr (.inl f))
    · have a := h (.inr (.inr (.inl f)))
      simp only [forms] at a
      rw [ite_eq_left hl, neg_dotProduct] at a; linarith
    · have a := h (.inr (.inr (.inr (.inl i))))
      simp only [forms] at a
      rw [ite_eq_left ⟨hf, hl⟩, neg_dotProduct] at a; linarith

/-- **Theorem 23 (b), the rays**, of `frailty.rst`. With `L` the lines that the cone of the ways holds and `L'` any
space across them, there are finitely many extreme rays of its part in `L'` such that every way is a vector of `L`
and a sum of these rays with weights that are not below 0. -/
theorem ways_rays {L L' : Submodule ℝ (κ → ℝ)} (hL : ∀ w, w ∈ L ↔ Cone d w ∧ Cone d (-w)) (hc : IsCompl L L') :
    ∃ R : Finset (κ → ℝ), (∀ ρ ∈ R, IsRay {w | w ∈ L' ∧ Cone d w} ρ) ∧
      ∀ w, Cone d w → ∃ l ∈ L, ∃ r ∈ sums R, w = l + r := by
  have := minkowski_weyl (forms d) (L := L) (L' := L') (fun w => by
    rw [hL, cone_forms, cone_forms]
    constructor
    · rintro ⟨h1, h2⟩ i
      have := h2 i; rw [dotProduct_neg] at this
      exact le_antisymm (by linarith) (h1 i)
    · intro h; exact ⟨fun i => (h i).ge, fun i => by rw [dotProduct_neg, h i, neg_zero]⟩) hc
  simpa only [← cone_forms] using this

/-! ## A sum of ways -/

variable {J : Type*} [Fintype J] {w : κ → ℝ} {ρ : J → κ → ℝ} {l : J → ℝ}

lemma dot_sum (h : w = ∑ j, l j • ρ j) (a : κ → ℝ) : a ⬝ᵥ w = ∑ j, l j * (a ⬝ᵥ ρ j) := by
  rw [h, dotProduct_sum]; simp only [dotProduct_smul, smul_eq_mul]

/-- In a group with a failure an atom has the largest rate on the sum exactly where it has it on each of its ways. -/
lemma rate_iff (h : w = ∑ j, l j • ρ j) (hl : ∀ j, 0 < l j) (hρ : ∀ j, Cone d (ρ j)) (f : F) {i : ι}
    (hi : d.group i = d.group (d.at f)) :
    d.y i ⬝ᵥ w ≤ d.y (d.at f) ⬝ᵥ w ∧
      (d.y i ⬝ᵥ w = d.y (d.at f) ⬝ᵥ w ↔ ∀ j, d.y i ⬝ᵥ ρ j = d.y (d.at f) ⬝ᵥ ρ j) := by
  have le : ∀ j ∈ Finset.univ, l j * (d.y i ⬝ᵥ ρ j) ≤ l j * (d.y (d.at f) ⬝ᵥ ρ j) := fun j _ =>
    mul_le_mul_of_nonneg_left ((((cone_iff d _).mp (hρ j)).2.1 f).1 i hi) (hl j).le
  rw [dot_sum h, dot_sum h]
  refine ⟨Finset.sum_le_sum le, ?_⟩
  rw [Finset.sum_eq_sum_iff_of_le le]
  exact ⟨fun e j => mul_left_cancel₀ (hl j).ne' (e j (Finset.mem_univ j)), fun e j _ => by rw [e j]⟩

/-- **Theorem 23 (b), end**, of `frailty.rst`: if a sum of ways of the cone, with weights above 0, meets the condition on
the late entries in the groups with a failure, so does each of them. -/
theorem late_of_sum (h : w = ∑ j, l j • ρ j) (hl : ∀ j, 0 < l j) (hρ : ∀ j, Cone d (ρ j)) (hw : Cone d w)
    (hA : ∀ f, 0 < d.top w (d.group (d.at f)) →
      ∃ i, d.group i = d.group (d.at f) ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w (d.group (d.at f))) (j : J) :
    ∀ f, 0 < d.top (ρ j) (d.group (d.at f)) →
      ∃ i, d.group i = d.group (d.at f) ∧ d.late i ∧ d.y i ⬝ᵥ ρ j = d.top (ρ j) (d.group (d.at f)) := by
  intro f hj
  rw [← ((hρ j).2.1 f).1] at hj ⊢
  have pos : 0 < d.y (d.at f) ⬝ᵥ w := by
    rw [dot_sum h]
    refine Finset.sum_pos' (fun j _ => mul_nonneg (hl j).le ?_) ⟨j, Finset.mem_univ j, mul_pos (hl j) hj⟩
    exact (((cone_iff d _).mp (hρ j)).2.1 f).2.1
  rw [(hw.2.1 f).1] at pos
  obtain ⟨i, h1, h2, h3⟩ := hA f pos
  rw [← (hw.2.1 f).1] at h3
  exact ⟨i, h1, h2, ((rate_iff d h hl hρ f h1).2.mp h3) j⟩

/-! ## (c) -/

lemma tail_none_le {θ G H A : ℝ} (hθ : 0 < θ) (hA : 0 ≤ A) (hAH : A ≤ H) (h : 0 < G → 0 < A) :
    tail 0 θ G H A ≤ 0 := by
  unfold tail
  split_ifs with h1 h2
  · have := h h1
    have : 0 ≤ log (H / A) := log_nonneg (by rwa [one_le_div this])
    have : 0 ≤ 1 / θ * log (H / A) := by positivity
    simp; simpa using this
  · unfold part
    have h3 : log (1 + θ * A) ≤ log (1 + θ * H) := log_le_log (by positivity) (by gcongr)
    have := mul_le_mul_of_nonneg_left h3 (show 0 ≤ 1 / θ by positivity)
    simp only [Finset.range_zero, Finset.sum_empty, Nat.cast_zero, zero_add]; linarith
  · exact le_rfl

/-- What a group with a failure adds to `ℓ_ρ`, along the rest of the way, tends to what it adds to `ℓ_w`. -/
lemma term_along (h : w = ∑ j, l j • ρ j) (hl : ∀ j, 0 < l j) (hρ : ∀ j, Cone d (ρ j)) (hw : d.IsWay w) (hm : d.Meets w)
    (j : J) (φ : κ → ℝ) {θ : ℝ} (hθ : 0 < θ) (f : F) :
    Tendsto (fun s : ℝ => d.term (ρ j) (φ + s • (w - l j • ρ j)) θ (d.group (d.at f))) atTop
      (𝓝 (d.term w φ θ (d.group (d.at f)))) := by
  classical
  set g := d.group (d.at f) with hg
  have cw := cone_of_meets d hw hm
  set v := w - l j • ρ j with hv
  have wv : d.IsWay v := fun k hk => by simp [hv, hw k hk, (hρ j).1 k hk]
  have dv (a : κ → ℝ) : a ⬝ᵥ v = a ⬝ᵥ w - l j * (a ⬝ᵥ ρ j) := by
    rw [hv, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  -- the rest is a sum of the other ways
  have hvs (a : κ → ℝ) : a ⬝ᵥ v = ∑ i ∈ Finset.univ.erase j, l i * (a ⬝ᵥ ρ i) := by
    rw [dv, dot_sum h, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]; ring
  set I := (d.atoms g).filter fun i => d.y i ⬝ᵥ ρ j = d.top (ρ j) g with hI
  have tw : d.top w g = d.y (d.at f) ⬝ᵥ w := (cw.2.1 f).1.symm
  have tρ : d.top (ρ j) g = d.y (d.at f) ⬝ᵥ ρ j := ((hρ j).2.1 f).1.symm
  set G := d.y (d.at f) ⬝ᵥ v with hG
  have hr : ∀ i ∈ I, d.y i ⬝ᵥ v ≤ G := fun i hi => by
    have hi := Finset.mem_filter.mp hi
    have := (rate_iff d h hl hρ f ((mem_atoms d).mp hi.1)).1
    rw [hG, dv, dv, hi.2, tρ]; linarith
  have G0 : 0 ≤ G := by
    rw [hG, hvs]
    exact Finset.sum_nonneg fun i _ => mul_nonneg (hl i).le (((cone_iff d _).mp (hρ i)).2.1 f).2.1
  -- the same atoms are left
  have same : I.filter (fun i => d.y i ⬝ᵥ v = G) = (d.atoms g).filter fun i => d.y i ⬝ᵥ w = d.top w g := by
    ext i
    simp only [hI, Finset.mem_filter]
    constructor
    · rintro ⟨⟨h1, h2⟩, h3⟩
      refine ⟨h1, ?_⟩
      rw [hG, dv, dv, h2, tρ] at h3; rw [tw]; linarith
    · rintro ⟨h1, h2⟩
      rw [tw] at h2
      have h3 := (rate_iff d h hl hρ f ((mem_atoms d).mp h1)).2.mp h2 j
      exact ⟨⟨h1, by rw [tρ, h3]⟩, by rw [hG, dv, dv, h2, h3]⟩
  have deaths_rate : ∀ f' ∈ d.deaths g, d.y (d.at f') ⬝ᵥ v = G := fun f' hf' => by
    have hf' := (mem_deaths d).mp hf'
    rw [hG, dv, dv, (cw.2.1 f').1, ((hρ j).2.1 f').1, hf', ← tw, ← tρ]
  have a1 := fun s => (along d wv φ s).1
  have a2 := fun s => (along d wv φ s).2.1
  have a3 := fun s => (along d wv φ s).2.2
  have c0 : ∀ i ∈ I, 0 ≤ d.hazard φ i := fun i _ => (hazard_pos d φ i).le
  have e0 : ∀ i ∈ I, 0 ≤ d.entry φ i := fun i _ => entry_nonneg d φ i
  have H' (s : ℝ) : d.mainHazard (φ + s • v) (ρ j) g = grow I (d.hazard φ) (fun i => d.y i ⬝ᵥ v) s := by
    unfold Growing.mainHazard grow
    exact Finset.sum_congr (by ext; simp [hI]) fun i _ => a1 s i
  have A' (s : ℝ) : d.mainEntry (φ + s • v) (ρ j) g = grow I (d.entry φ) (fun i => d.y i ⬝ᵥ v) s := by
    unfold Growing.mainEntry grow
    exact Finset.sum_congr (by ext; simp [hI]) fun i _ => a2 s i
  have Hw : ∑ i ∈ I with d.y i ⬝ᵥ v = G, d.hazard φ i = d.mainHazard φ w g := by
    unfold Growing.mainHazard; exact Finset.sum_congr (by rw [same]) fun _ _ => rfl
  have Aw : ∑ i ∈ I with d.y i ⬝ᵥ v = G, d.entry φ i = d.mainEntry φ w g := by
    unfold Growing.mainEntry; exact Finset.sum_congr (by rw [same]) fun _ _ => rfl
  have Hp : 0 < d.mainHazard φ w g := mainHazard_pos d φ w (d.at f)
  have fails (s : ℝ) : ∑ f' ∈ d.deaths g, (d.y (d.at f') ⬝ᵥ (φ + s • v) + d.haz f' (φ + s • v)) =
      ∑ f' ∈ d.deaths g, (d.y (d.at f') ⬝ᵥ φ + d.haz f' φ) + s * ((d.deaths g).card * G) := by
    simp only [a3]
    have e : ∑ f' ∈ d.deaths g, s * (d.y (d.at f') ⬝ᵥ v) = ∑ f' ∈ d.deaths g, s * G :=
      Finset.sum_congr rfl fun f' hf' => by rw [deaths_rate f' hf']
    rw [Finset.sum_add_distrib, e, Finset.sum_const, nsmul_eq_mul]; ring
  unfold Growing.term
  simp only [H', A', fails]
  have twG : d.top w g = G + l j * d.top (ρ j) g := by rw [tw, tρ, hG, dv]; ring
  have ρ0 : 0 ≤ d.top (ρ j) g := ((hρ j).2.1 f).2.1
  rcases ρ0.eq_or_lt with h0 | h0
  · -- the hazards of the group stay along `ρ`: (a) for the rest
    have e1 : d.top w g = G := by rw [twG, ← h0]; ring
    have lim := group_tends (D := (d.deaths g).card) hθ c0 e0 hr (Or.inl G0) (fun _ => by rw [Hw]; exact Hp)
      (fun hpos => by rw [Aw]; exact mainEntry_pos d φ (hm.late g (by rw [e1]; exact hpos)))
    rw [Hw, Aw] at lim
    rw [e1]
    refine (lim.const_add _).congr fun s => ?_
    unfold tail
    rw [ite_eq_right (by rw [← h0]; exact lt_irrefl _), ite_eq_left h0.symm]; ring
  · -- they grow along `ρ`: the powers cancel
    have wpos : 0 < d.top w g := by rw [twG]; have := mul_pos (hl j) h0; linarith
    have Ap := mainEntry_pos d φ (hm.late g wpos)
    have lc := grow_limit I (d.hazard φ) hr
    have le := grow_limit I (d.entry φ) hr
    rw [Hw] at lc; rw [Aw] at le
    unfold tail
    rw [ite_eq_left wpos]
    simp only [ite_eq_left h0]
    have t1 := (lc.const_mul θ).log (by positivity)
    have t2 := (lc.div le Ap.ne').log (by positivity)
    have := (((tendsto_const_nhds (x := ∑ k ∈ Finset.range (d.deaths g).card, log (1 + k * θ))).sub
      (t1.const_mul ((d.deaths g).card : ℝ))).sub (t2.const_mul (1 / θ))).const_add
        (∑ f' ∈ d.deaths g, (d.y (d.at f') ⬝ᵥ φ + d.haz f' φ))
    refine this.congr' ?_
    have ev := le.eventually (lt_mem_nhds Ap)
    have ev2 := lc.eventually (lt_mem_nhds Hp)
    filter_upwards [ev, ev2] with s h1 h2
    have g1 := pos_of_mul_pos_right h2 (exp_pos _).le
    have E := exp_pos (-(s * G))
    have k1 : log (θ * (exp (-(s * G)) * grow I (d.hazard φ) (fun i => d.y i ⬝ᵥ v) s)) =
        -(s * G) + log (θ * grow I (d.hazard φ) (fun i => d.y i ⬝ᵥ v) s) := by
      rw [mul_left_comm, log_mul E.ne' (by positivity), log_exp]
    have k2 : exp (-(s * G)) * grow I (d.hazard φ) (fun i => d.y i ⬝ᵥ v) s /
        (exp (-(s * G)) * grow I (d.entry φ) (fun i => d.y i ⬝ᵥ v) s) =
        grow I (d.hazard φ) (fun i => d.y i ⬝ᵥ v) s / grow I (d.entry φ) (fun i => d.y i ⬝ᵥ v) s :=
      mul_div_mul_left _ _ E.ne'
    simp only [Pi.div_apply]
    rw [k1, k2]; ring

/-- **Theorem 23 (c)** of `frailty.rst`. Let the way `w` meet the conditions of (a) and be a sum, with weights above 0,
of ways `ρ j` of the cone. Then `ℓ_w` is nowhere above the supremum of `ℓ_ρ` over the parameters, at the same
variance, with the groups left out that have no failure. A group without a failure may be kept in `ℓ_ρ` if on each
of the ways all its atoms have one rate, and these are above 0 on `w` and on `ρ`: `keep` holds the groups that are
kept, those with a failure among them. -/
theorem ways_sup (h : w = ∑ j, l j • ρ j) (hl : ∀ j, 0 < l j) (hρ : ∀ j, Cone d (ρ j)) (hw : d.IsWay w) (hm : d.Meets w)
    (j : J) {keep : Finset γ} (hf : ∀ f, d.group (d.at f) ∈ keep)
    (hk : ∀ g ∈ keep, (¬ ∃ f, d.group (d.at f) = g) → 0 < d.top w g ∧ 0 < d.top (ρ j) g ∧
      ∀ j' i, d.group i = g → d.y i ⬝ᵥ ρ j' = d.top (ρ j') g) (φ : κ → ℝ) {θ : ℝ} (hθ : 0 < θ) {M : ℝ}
    (hM : ∀ φ', (∀ k, d.isShape k → φ' k = φ k) → ∑ g ∈ keep, d.term (ρ j) φ' θ g ≤ M) :
    ∑ g, d.term w φ θ g ≤ M := by
  classical
  set v := w - l j • ρ j with hv
  have wv : d.IsWay v := fun k hk => by simp [hv, hw k hk, (hρ j).1 k hk]
  -- the groups that are left out add at most 0
  have out : ∑ g, d.term w φ θ g ≤ ∑ g ∈ keep, d.term w φ θ g := by
    rw [← Finset.sum_add_sum_compl keep]
    have : ∑ g ∈ keepᶜ, d.term w φ θ g ≤ 0 := by
      refine Finset.sum_nonpos fun g hg => ?_
      have e : d.deaths g = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]
        intro f hf'
        rw [mem_deaths] at hf'
        exact (Finset.mem_compl.mp hg) (hf' ▸ hf f)
      unfold Growing.term
      rw [e, Finset.sum_empty, zero_add, Finset.card_empty]
      exact tail_none_le hθ (mainEntry_nonneg d φ w g) (Finset.sum_le_sum fun i _ => entry_le d φ i)
        fun h0 => mainEntry_pos d φ (hm.late g h0)
    linarith
  refine out.trans ?_
  have lim : Tendsto (fun s : ℝ => ∑ g ∈ keep, d.term (ρ j) (φ + s • v) θ g) atTop
      (𝓝 (∑ g ∈ keep, d.term w φ θ g)) := by
    refine tendsto_finsetSum _ fun g hg => ?_
    by_cases hfg : ∃ f, d.group (d.at f) = g
    · obtain ⟨f, rfl⟩ := hfg
      exact term_along d h hl hρ hw hm j φ hθ f
    · -- all its hazards move by one factor
      obtain ⟨k1, k2, k3⟩ := hk g hg hfg
      have e : d.deaths g = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]; exact fun f hf' => hfg ⟨f, (mem_deaths d).mp hf'⟩
      have rw' (i : ι) (hi : d.group i = g) : d.y i ⬝ᵥ w = d.top w g := by
        have all : ∀ i, d.group i = g → d.y i ⬝ᵥ w = ∑ j', l j' * d.top (ρ j') g := fun i hi => by
          rw [dot_sum h]; exact Finset.sum_congr rfl fun j' _ => by rw [k3 j' i hi]
        subst hi
        obtain ⟨i', hi', e'⟩ := top_attained d w i
        rw [← e', all i rfl, all i' hi']
      have fw : (d.atoms g).filter (fun i => d.y i ⬝ᵥ w = d.top w g) = d.atoms g :=
        Finset.filter_true_of_mem fun i hi => rw' i ((mem_atoms d).mp hi)
      have fρ : (d.atoms g).filter (fun i => d.y i ⬝ᵥ ρ j = d.top (ρ j) g) = d.atoms g :=
        Finset.filter_true_of_mem fun i hi => k3 j i ((mem_atoms d).mp hi)
      have both : (d.atoms g).filter (fun i => d.y i ⬝ᵥ ρ j = d.top (ρ j) g) =
          (d.atoms g).filter fun i => d.y i ⬝ᵥ w = d.top w g := fρ.trans fw.symm
      refine tendsto_const_nhds.congr fun s => ?_
      unfold Growing.term
      rw [e, Finset.sum_empty, Finset.sum_empty, Finset.card_empty]
      unfold tail
      rw [ite_eq_left k1, ite_eq_left k2]
      have c (i : ι) (hi : i ∈ d.atoms g) : d.y i ⬝ᵥ v = d.top w g - l j * d.top (ρ j) g := by
        have hi := (mem_atoms d).mp hi
        rw [hv, dotProduct_sub, dotProduct_smul, smul_eq_mul, rw' i hi, k3 j i hi]
      obtain ⟨a1, a2, -⟩ := along d wv φ s
      have eH : d.mainHazard (φ + s • v) (ρ j) g = d.mainHazard φ w g * exp (s * (d.top w g - l j * d.top (ρ j) g)) := by
        unfold Growing.mainHazard
        rw [Finset.sum_mul]
        refine Finset.sum_congr both fun i hi => ?_
        rw [a1, c i (Finset.mem_filter.mp hi).1]
      have eA : d.mainEntry (φ + s • v) (ρ j) g = d.mainEntry φ w g * exp (s * (d.top w g - l j * d.top (ρ j) g)) := by
        unfold Growing.mainEntry
        rw [Finset.sum_mul]
        refine Finset.sum_congr both fun i hi => ?_
        rw [a2, c i (Finset.mem_filter.mp hi).1]
      rw [eH, eA, mul_div_mul_right _ _ (exp_pos _).ne']
      simp
  refine le_of_tendsto' lim fun s => hM _ fun k hk => by simp [wv k hk]

/-- **Theorem 23 (c), the hazard at `z`**: if the hazard of some cause at `z` grows on a sum of ways, it does on one
of them. -/
theorem grows_on_ray (h : w = ∑ j, l j • ρ j) (hl : ∀ j, 0 < l j) {a : κ → ℝ} (ha : 0 < a ⬝ᵥ w) : ∃ j, 0 < a ⬝ᵥ ρ j := by
  by_contra hn
  push Not at hn
  rw [dot_sum h] at ha
  have := Finset.sum_nonpos fun j (_ : j ∈ Finset.univ) => mul_nonpos_of_nonneg_of_nonpos (hl j).le (hn j)
  linarith

#print axioms cone_forms
#print axioms ways_rays
#print axioms late_of_sum
#print axioms ways_sup
#print axioms grows_on_ray

end Surpyval.FrailtyRays
