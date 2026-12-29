import SurpyvalProofs.EquivalenceEntry
import SurpyvalProofs.EquivalenceGammaShape
import SurpyvalProofs.GeneralLogConcave

/-!
# No best answer: a Gamma, with censored rows and late entry

`docs/proofs/equivalence_ageing.rst`, Propositions 1 and 2 and the first condition of Theorem 1, for a Gamma. The log of a Gamma age is a law with a log-concave density too, one for each shape; it has no spread that is free, but as the shape grows its density gets as high as wanted. All that is
used is this: a sequence of such laws whose highest density `M` goes to infinity. The place is put where the age `T` is the median.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceGammaNone

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceExists Surpyval.EquivalenceNone Surpyval.EquivalenceEntry Surpyval.EquivalenceGammaShape

/-! ## One law with a high density -/

section One

variable {K : Law} {M m : ℝ}

/-- `M` is the highest density of the law. -/
def Peak (K : Law) (M : ℝ) : Prop := ∃ x, K.phi x = M ∧ ∀ w, K.phi w ≤ M

lemma exists_median (K : Law) : ∃ m, K.F m = 1 / 2 := by
  have hc := cont_F K
  obtain ⟨u, hu⟩ := (K.tendsto_F.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))).exists
  obtain ⟨v, hv⟩ := ((tendsto_F_one (K := K)).eventually (lt_mem_nhds (show (1 / 2 : ℝ) < 1 by norm_num))).exists
  obtain ⟨m, _, h⟩ := intermediate_value_uIcc (hc.continuousOn (s := uIcc u v)) (show (1 / 2 : ℝ) ∈ uIcc (K.F u) (K.F v) from Icc_subset_uIcc ⟨hu.le, hv.le⟩)
  exact ⟨m, h⟩

/-- The hazard rises. -/
lemma hazard_mono (K : Law) : Monotone fun w => K.phi w / K.S w := by
  have dd : ∀ w, ∃ c < 0, HasDerivAt (fun w => -K.phi w / K.S w) c w := fun w => by
    obtain ⟨h1, h2⟩ := K.right_second_slope (p := w) (p' := 1)
    obtain ⟨g, g1, g2⟩ := h1
    have dl : ∀ w, HasDerivAt (fun w => log (K.S w)) (-K.phi w / K.S w) w := fun w => (K.hasDerivAt_S w).log (K.S_pos w).ne'
    have hs : ∀ t : ℝ, HasDerivAt (fun t : ℝ => w + t * 1) 1 t := fun t => by simpa using (hasDerivAt_id t).const_add w
    have e : g =ᶠ[𝓝 0] fun t => -K.phi (w + t * 1) / K.S (w + t * 1) := by
      filter_upwards [g1] with t ht
      exact ht.unique (by simpa [Function.comp_def] using (dl (w + t * 1)).comp t (hs t))
    have h3 := g2.congr_of_eventuallyEq e.symm
    refine ⟨_, h2 one_ne_zero, ?_⟩
    have hb : HasDerivAt (fun x => x - w) 1 w := (hasDerivAt_id w).sub_const w
    have h5 := HasDerivAt.comp (h₂ := fun t => -K.phi (w + t * 1) / K.S (w + t * 1)) w (by simpa using h3) hb
    simpa [Function.comp_def] using h5
  have anti : Antitone fun w => -K.phi w / K.S w := antitone_of_deriv_nonpos (fun w => by obtain ⟨c, _, h⟩ := dd w; exact h.differentiableAt) fun w => by
    obtain ⟨c, hc, h⟩ := dd w; rw [h.deriv]; exact hc.le
  intro x y h
  have := anti h
  simp only [neg_div] at this; exact neg_le_neg_iff.1 this

lemma peak_mirror (h : Peak K M) : Peak K.mirror M := by
  obtain ⟨x, hx, hm⟩ := h
  exact ⟨-x, by rw [Law.mirror_phi, neg_neg]; exact hx, fun w => by rw [Law.mirror_phi]; exact hm _⟩

lemma peak_pos (h : Peak K M) : 0 < M := by obtain ⟨x, hx, _⟩ := h; rw [← hx]; exact K.phi_pos x

/-- The density is at least `M` times the smaller tail. -/
lemma phi_ge (h : Peak K M) (w : ℝ) : M * min (K.F w) (K.S w) ≤ K.phi w := by
  have hM := peak_pos h
  have right : ∀ {K : Law} {w x : ℝ}, K.phi x = M → x ≤ w → M * K.S w ≤ K.phi w := fun {K w x} hx hxw => by
    have h1 := hazard_mono K hxw
    simp only at h1
    rw [hx] at h1
    have h2 : M ≤ M / K.S x := by rw [le_div_iff₀ (K.S_pos x)]; nlinarith [K.S_lt_one x]
    exact (le_div_iff₀ (K.S_pos w)).1 (h2.trans h1)
  obtain ⟨x, hx, _⟩ := h
  rcases le_total x w with hxw | hxw
  · exact (mul_le_mul_of_nonneg_left (min_le_right _ _) hM.le).trans (right hx hxw)
  · have h1 := right (K := K.mirror) (x := -x) (w := -w) (by rw [Law.mirror_phi, neg_neg]; exact hx) (neg_le_neg hxw)
    rw [Law.mirror_phi, neg_neg, ← K.F_eq] at h1
    exact (mul_le_mul_of_nonneg_left (min_le_left _ _) hM.le).trans h1

lemma half_S (hm : K.F m = 1 / 2) : K.S m = 1 / 2 := by linarith [K.F_add_S m]

variable (h : Peak K M) (hm : K.F m = 1 / 2)
include h hm

/-- Above the median the log of `S` falls at least by `M` for each unit. -/
lemma outlive_falls {u d : ℝ} (hu : 0 ≤ u) (hd : 0 ≤ d) : K.S (m + u + d) ≤ exp (-(M * d)) * K.S (m + u) := by
  have hz : ∀ w, m ≤ w → M ≤ K.phi w / K.S w := fun w hw => by
    refine le_trans ?_ (hazard_mono K hw)
    have := phi_ge h m
    rw [hm, half_S hm, min_self] at this
    simp only; rw [half_S hm, le_div_iff₀ (by norm_num)]; exact this
  have mono : AntitoneOn (fun w => log (K.S w) + M * w) (Ici m) := by
    have dl : ∀ w, HasDerivAt (fun w => log (K.S w) + M * w) (-K.phi w / K.S w + M) w := fun w => by
      exact (((K.hasDerivAt_S w).log (K.S_pos w).ne').add ((hasDerivAt_id w).const_mul M)).congr_deriv (by simp)
    refine antitoneOn_of_deriv_nonpos (convex_Ici m) (fun w _ => (dl w).continuousAt.continuousWithinAt) (fun w _ => (dl w).differentiableAt.differentiableWithinAt) fun w hw => ?_
    rw [interior_Ici] at hw
    rw [(dl w).deriv, neg_div]; linarith [hz w (le_of_lt hw)]
  have h1 := mono (mem_Ici.2 (by linarith : m ≤ m + u)) (mem_Ici.2 (by linarith : m ≤ m + u + d)) (by linarith)
  simp only at h1
  rw [← log_le_log_iff (K.S_pos _) (mul_pos (exp_pos _) (K.S_pos _)), log_mul (exp_pos _).ne' (K.S_pos _).ne', log_exp]
  linarith

/-- Far above and far below the median. -/
lemma outlive_far {v : ℝ} (hv : 0 ≤ v) : K.S (m + v) ≤ exp (-(M * v)) := by
  have h1 := outlive_falls h hm le_rfl hv
  rw [add_zero, half_S hm] at h1
  linarith [exp_pos (-(M * v))]

lemma failed_far {v : ℝ} (hv : v ≤ 0) : K.F (m + v) ≤ exp (M * v) := by
  have h1 := outlive_far (K := K.mirror) (m := -m) (peak_mirror h) (by
    have : K.mirror.S (-m) = 1 / 2 := by rw [← K.F_eq]; exact hm
    linarith [K.mirror.F_add_S (-m)]) (v := -v) (by linarith)
  rw [K.F_eq]
  have e : -(m + v) = -m + -v := by ring
  rw [e]; refine h1.trans (le_of_eq ?_); congr 1; ring

/-- At the median and a little after it. -/
lemma near_median {v : ℝ} (h0 : 0 ≤ v) (h1 : M * v ≤ 1 / 4) : 1 / 2 ≤ K.F (m + v) ∧ 1 / 4 ≤ K.S (m + v) ∧ M / 4 ≤ K.phi (m + v) := by
  have a1 : 1 / 2 ≤ K.F (m + v) := by rw [← hm]; exact K.F_strictMono.monotone (by linarith)
  have a2 : K.F (m + v) - K.F m ≤ M * v := by
    obtain ⟨x, _, hx⟩ := h
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := K.F) (f' := K.phi) (C := M) (s := univ) (fun w _ => (K.hasDerivAt_F w).hasDerivWithinAt)
      (fun w _ => by rw [Real.norm_of_nonneg (K.phi_pos w).le]; exact hx w) convex_univ (mem_univ m) (mem_univ (m + v))
    rw [add_sub_cancel_left, Real.norm_of_nonneg h0] at this
    exact (le_abs_self _).trans this
  have a3 : 1 / 4 ≤ K.S (m + v) := by linarith [K.F_add_S (m + v)]
  refine ⟨a1, a3, ?_⟩
  have := phi_ge h (m + v)
  have h2 : M * (1 / 4) ≤ M * min (K.F (m + v)) (K.S (m + v)) := mul_le_mul_of_nonneg_left (le_min (by linarith) a3) (peak_pos h).le
  linarith

/-- A range that starts and ends near the median. -/
lemma near_range {v u : ℝ} (h0 : 0 ≤ v) (hvu : v < u) (h1 : M * u ≤ 1 / 4) : M * (u - v) / 4 ≤ K.F (m + u) - K.F (m + v) := by
  obtain ⟨w, hw, e⟩ := exists_hasDerivAt_eq_slope K.F K.phi (show m + v < m + u by linarith) (cont_F K).continuousOn fun w _ => K.hasDerivAt_F w
  have hM := peak_pos h
  have h2 := (near_median h hm (v := w - m) (by linarith [hw.1]) (by have := mul_le_mul_of_nonneg_left (show w - m ≤ u by linarith [hw.2]) hM.le; linarith)).2.2
  rw [add_sub_cancel] at h2
  rw [eq_div_iff (by linarith)] at e
  rw [← e]
  have := mul_le_mul_of_nonneg_right h2 (show 0 ≤ m + u - (m + v) by linarith)
  linarith

end One

/-! ## A sequence of laws -/

/-- The way that the readings go as the laws get higher. `V x j` is how far the log age of the reading `x` is from the median. A reading that comes before the age `T` at the share `t₀` goes far below the median, one after it far above, and one at it stays next to it. `H` is a bound on the first clock. -/
structure Path (K : ℕ → Law) (M : ℕ → ℝ) (H t₀ T : ℝ) where
  t : ℕ → ℝ
  a : ℕ → ℝ
  m : ℕ → ℝ
  V : ℝ × ℝ → ℕ → ℝ
  median : ∀ j, (K j).F (m j) = 1 / 2
  inside : ∀ᶠ j in atTop, t j ∈ Ioo (0 : ℝ) 1
  place : ∀ x, Used x → ∀ᶠ j in atTop, 1 * log (age (t j) x) - a j = m j + V x j
  before : ∀ x, Used x → age t₀ x < T → Tendsto (fun j => M j * V x j) atTop atBot
  at_it : ∀ x, Used x → x.1 ≤ H → age t₀ x = T → ∀ᶠ j in atTop, 0 ≤ V x j ∧ M j * V x j ≤ 1 / 4
  after : ∀ x, Used x → T < age t₀ x → Tendsto (fun j => M j * V x j) atTop atTop
  gap : ∀ l r, Used l → l.1 ≤ r.1 → l.2 ≤ r.2 → l ≠ r → T ≤ age t₀ l → ∃ g > 0, ∀ᶠ j in atTop, g ≤ M j * (V r j - V l j)

/-- The largest reading of the first clock of a row. -/
def big : Row → ℝ
  | .failedAt r | .running r | .failedBy r => r.1
  | .failedBetween _ r => r.1

section Rows

variable {K : ℕ → Law} {M : ℕ → ℝ} {H t₀ T : ℝ} (hK : ∀ j, Peak (K j) (M j)) (P : Path K M H t₀ T)
include hK

lemma at_pos {x : ℝ × ℝ} (hx : Used x) : ∀ᶠ j in atTop, 0 < age (P.t j) x := P.inside.mono fun j hj => age_pos hj hx

lemma sign_after {x : ℝ × ℝ} (hx : Used x) (h : T < age t₀ x) : ∀ᶠ j in atTop, 0 ≤ P.V x j := by
  filter_upwards [(P.after x hx h).eventually_ge_atTop 0] with j hj
  exact nonneg_of_mul_nonneg_right hj (peak_pos (hK j))

lemma sign_before {x : ℝ × ℝ} (hx : Used x) (h : age t₀ x < T) : ∀ᶠ j in atTop, P.V x j ≤ 0 := by
  filter_upwards [(P.before x hx h).eventually_le_atBot 0] with j hj
  exact nonpos_of_mul_nonpos_right hj (peak_pos (hK j))

/-- What each reading has of the two chances. -/
lemma chance_before {x : ℝ × ℝ} (hx : Used x) (h : age t₀ x < T) : Tendsto (fun j => cdf (K j) (P.a j) 1 (age (P.t j) x)) atTop (𝓝 0) := by
  refine squeeze_zero' (Eventually.of_forall fun j => cdf_nonneg _ _ _) ?_ (tendsto_exp_atBot.comp (P.before x hx h))
  filter_upwards [at_pos hK P hx, P.place x hx, sign_before hK P hx h] with j h1 h2 h3
  rw [cdf, ite_eq_left h1, h2]; exact failed_far (hK j) (P.median j) h3

lemma chance_after {x : ℝ × ℝ} (hx : Used x) (h : T < age t₀ x) : Tendsto (fun j => 1 - cdf (K j) (P.a j) 1 (age (P.t j) x)) atTop (𝓝 0) := by
  refine squeeze_zero' (Eventually.of_forall fun j => sub_nonneg.2 (cdf_lt_one _ _ _).le) ?_ (tendsto_exp_neg_atTop_nhds_zero.comp (P.after x hx h))
  filter_upwards [at_pos hK P hx, P.place x hx, sign_after hK P hx h] with j h1 h2 h3
  rw [cdf, ite_eq_left h1, h2]
  have := outlive_far (hK j) (P.median j) h3
  simp only [Function.comp]; linarith [(K j).F_add_S (P.m j + P.V x j)]

lemma chance_at {x : ℝ × ℝ} (hx : Used x) (hH : x.1 ≤ H) (h : age t₀ x = T) :
    ∀ᶠ j in atTop, 1 / 2 ≤ cdf (K j) (P.a j) 1 (age (P.t j) x) ∧ 1 / 4 ≤ 1 - cdf (K j) (P.a j) 1 (age (P.t j) x) ∧ M j / 4 ≤ dens (K j) (P.a j) 1 (age (P.t j) x) := by
  filter_upwards [at_pos hK P hx, P.place x hx, P.at_it x hx hH h] with j h1 h2 h3
  rw [cdf, dens, ite_eq_left h1, ite_eq_left h1, h2, one_mul]
  obtain ⟨a1, a2, a3⟩ := near_median (hK j) (P.median j) h3.1 h3.2
  exact ⟨a1, by linarith [(K j).F_add_S (P.m j + P.V x j)], a3⟩

lemma chance_from {x : ℝ × ℝ} (hx : Used x) (hH : x.1 ≤ H) (h : T ≤ age t₀ x) : ∀ᶠ j in atTop, 1 / 2 ≤ cdf (K j) (P.a j) 1 (age (P.t j) x) := by
  rcases h.eq_or_lt with h | h
  · exact (chance_at hK P hx hH h.symm).mono fun _ h => h.1
  · filter_upwards [(chance_after hK P hx h).eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))] with j hj using by linarith

/-- An interval that holds `T`, at an end or not, keeps a chance. -/
lemma keeps_interval {l r : ℝ × ℝ} (hl : Used l) (h1 : l.1 ≤ r.1) (h2 : l.2 ≤ r.2) (h3 : l ≠ r) (hH : r.1 ≤ H) (hlT : age t₀ l ≤ T) (hTr : T ≤ age t₀ r) :
    ∃ c > 0, ∀ᶠ j in atTop, c ≤ cdf (K j) (P.a j) 1 (age (P.t j) r) - cdf (K j) (P.a j) 1 (age (P.t j) l) := by
  have ur : Used r := ⟨hl.1.trans h1, hl.2.1.trans h2, by linarith [hl.2.2]⟩
  rcases hlT.eq_or_lt with h | h
  · rcases hTr.eq_or_lt with h' | h'
    · obtain ⟨g, hg, hgap⟩ := P.gap l r hl h1 h2 h3 h.ge
      refine ⟨g / 4, by positivity, ?_⟩
      filter_upwards [hgap, at_pos hK P hl, at_pos hK P ur, P.place l hl, P.place r ur, P.at_it l hl (h1.trans hH) h, P.at_it r ur hH h'.symm] with j a1 a2 a3 a4 a5 a6 a7
      have hM := peak_pos (hK j)
      have hlt : P.V l j < P.V r j := sub_pos.1 ((pos_iff_pos_of_mul_pos (hg.trans_le a1)).1 hM)
      rw [cdf, cdf, ite_eq_left a2, ite_eq_left a3, a4, a5]
      have := near_range (hK j) (P.median j) a6.1 hlt a7.2
      linarith
    · refine ⟨1 / 8, by norm_num, ?_⟩
      filter_upwards [chance_at hK P hl (h1.trans hH) h, (chance_after hK P ur h').eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 8 by norm_num))] with j a1 a2
      linarith [a1.2.1]
  · refine ⟨1 / 4, by norm_num, ?_⟩
    filter_upwards [chance_from hK P ur hH hTr, (chance_before hK P hl h).eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 4 by norm_num))] with j a1 a2
    linarith

/-- A unit found failed after an entry that is not before `T`. -/
lemma found_after {l r : ℝ × ℝ} (hl : Used l) (h1 : l.1 ≤ r.1) (h2 : l.2 ≤ r.2) (h3 : l ≠ r) (hH : l.1 ≤ H) (h : T ≤ age t₀ l) :
    ∀ᶠ j in atTop, 1 - exp (-(M j * (P.V r j - P.V l j))) ≤ given (K j) (age (P.t j)) (P.a j) 1 (some l) (.failedBy r) := by
  have ur : Used r := ⟨hl.1.trans h1, hl.2.1.trans h2, by linarith [hl.2.2]⟩
  obtain ⟨g, hg, hgap⟩ := P.gap l r hl h1 h2 h3 h
  have hs : ∀ᶠ j in atTop, 0 ≤ P.V l j := by
    rcases h.eq_or_lt with h | h
    · exact (P.at_it l hl hH h.symm).mono fun _ h => h.1
    · exact sign_after hK P hl h
  filter_upwards [hgap, at_pos hK P hl, at_pos hK P ur, P.place l hl, P.place r ur, hs] with j a1 a2 a3 a4 a5 a6
  have hM := peak_pos (hK j)
  have hlt : P.V l j < P.V r j := sub_pos.1 ((pos_iff_pos_of_mul_pos (hg.trans_le a1)).1 hM)
  rw [given_found a2 a3, a4, a5]
  have h4 := outlive_falls (hK j) (P.median j) a6 (sub_nonneg.2 hlt.le)
  rw [show P.m j + P.V l j + (P.V r j - P.V l j) = P.m j + P.V r j by ring] at h4
  have h5 := (div_le_iff₀ ((K j).S_pos _)).2 h4
  linarith

/-- Every row keeps a chance along the path, and a failure at `T` has a density that grows as `M`. -/
lemma keeps_row {R : Row} (hR : R.Legal) (hH : big R ≤ H) {e : Option (ℝ × ℝ)} (he : ∀ l, e = some l → Used l ∧ ∀ r, R = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) (hs : Suits t₀ T R) :
    ∃ c > 0, ∀ᶠ j in atTop, c * M j ^ R.exact ≤ given (K j) (age (P.t j)) (P.a j) 1 e R := by
  have plain : (∀ r, R ≠ .failedBy r) ∨ e = none → (∃ c > 0, ∀ᶠ j in atTop, c * M j ^ R.exact ≤ R.term (K j) (age (P.t j)) (P.a j) 1) → ∃ c > 0, ∀ᶠ j in atTop, c * M j ^ R.exact ≤ given (K j) (age (P.t j)) (P.a j) 1 e R :=
    fun h ⟨c, hc, h1⟩ => ⟨c, hc, by filter_upwards [h1, P.inside] with j h2 h3 using h2.trans (given_ge h (term_nonneg hR ⟨h3.1.le, h3.2.le⟩ one_pos))⟩
  cases R with
  | failedAt r =>
    refine plain (.inl fun _ h => by cases h) ⟨1 / 4, by norm_num, ?_⟩
    filter_upwards [chance_at hK P hR hH hs] with j h
    simp only [Row.exact, rpow_one, Row.term]; linarith [h.2.2]
  | running r =>
    refine plain (.inl fun _ h => by cases h) ⟨1 / 4, by norm_num, ?_⟩
    simp only [Row.exact, rpow_zero, mul_one, Row.term]
    rcases (hs : age t₀ r ≤ T).eq_or_lt with h | h
    · exact (chance_at hK P hR hH h).mono fun _ h => h.2.1
    · filter_upwards [(chance_before hK P hR h).eventually (gt_mem_nhds (show (0 : ℝ) < 3 / 4 by norm_num))] with j hj using by linarith
  | failedBetween l r =>
    obtain ⟨c, hc, h⟩ := keeps_interval hK P hR.1 hR.2.1 hR.2.2.1 hR.2.2.2 hH hs.1 hs.2
    exact plain (.inl fun _ h => by cases h) ⟨c, hc, by simpa only [Row.exact, rpow_zero, mul_one, Row.term] using h⟩
  | failedBy r =>
    cases e with
    | none =>
      refine plain (.inr rfl) ⟨1 / 2, by norm_num, ?_⟩
      simpa only [Row.exact, rpow_zero, mul_one, Row.term] using chance_from hK P hR hH hs
    | some l =>
      obtain ⟨ul, h⟩ := he l rfl
      obtain ⟨h1, h2, h3⟩ := h r rfl
      simp only [Row.exact, rpow_zero, mul_one]
      rcases le_total (age t₀ l) T with h4 | h4
      · obtain ⟨c, hc, h5⟩ := keeps_interval hK P ul h1 h2 h3 hH h4 hs
        refine ⟨c, hc, ?_⟩
        filter_upwards [h5, P.inside] with j h6 h7
        exact h6.trans (given_ge (e := some l) (R := .failedBetween l r) (.inl fun _ h => by cases h) (term_nonneg (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ ⟨h7.1.le, h7.2.le⟩ one_pos))
      · obtain ⟨g, hg, hgap⟩ := P.gap l r ul h1 h2 h3 h4
        refine ⟨1 - exp (-g), sub_pos.2 (exp_lt_one_iff.2 (by linarith)), ?_⟩
        filter_upwards [found_after hK P ul h1 h2 h3 (h1.trans hH) h4, hgap] with j h5 h6
        exact le_trans (sub_le_sub_left (exp_le_exp.2 (by linarith)) _) h5

end Rows

/-! ## The two paths -/

section Paths

variable {K : ℕ → Law} {M : ℕ → ℝ} (hK : ∀ j, Peak (K j) (M j)) (hM : Tendsto M atTop atTop)
include hK hM

/-- At a share between the ends. -/
lemma path_inside (H : ℝ) {t₀ T : ℝ} (ht : t₀ ∈ Ioo (0 : ℝ) 1) (hT : 0 < T) : ∃ P : Path K M H t₀ T, ∀ j, P.t j = t₀ := by
  choose m hm using fun j => exists_median (K j)
  have pos := fun x (hx : Used x) => age_pos ht hx
  refine ⟨{ t := fun _ => t₀, a := fun j => log T - m j, m := m, V := fun x _ => log (age t₀ x / T), median := hm, inside := Eventually.of_forall fun _ => ht, place := ?_, before := ?_, at_it := ?_, after := ?_, gap := ?_ }, fun _ => rfl⟩
  · exact fun x hx => Eventually.of_forall fun j => by rw [log_div (pos x hx).ne' hT.ne']; ring
  · exact fun x hx h => hM.atTop_mul_const_of_neg (log_neg (div_pos (pos x hx) hT) ((div_lt_one hT).2 h))
  · exact fun x hx _ h => Eventually.of_forall fun j => by rw [h, div_self hT.ne', log_one]; norm_num
  · exact fun x hx h => hM.atTop_mul_const (log_pos ((one_lt_div hT).2 h))
  · intro l r hl h1 h2 h3 _
    have hlt : age t₀ l < age t₀ r := by
      have a1 : 0 < 1 - t₀ := by linarith [ht.2]
      unfold age
      rcases lt_of_legal h1 h2 h3 with h | h
      · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
      · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
    have h4 : 0 < log (age t₀ r / T) - log (age t₀ l / T) := sub_pos.2 (log_lt_log (div_pos (pos l hl) hT) (div_lt_div_of_pos_right hlt hT))
    exact ⟨1, one_pos, (hM.atTop_mul_const h4).eventually_ge_atTop 1⟩

/-- To the second clock's end. -/
lemma path_end {H T : ℝ} (hH : 0 ≤ H) (hT : 0 < T) : Nonempty (Path K M H 1 T) := by
  choose m hm using fun j => exists_median (K j)
  set R := 8 * (H / T + 1) with hR
  have R0 : 0 < R := by positivity
  set k : ℕ → ℝ := fun j => R * M j with hk
  have hk1 : Tendsto k atTop atTop := hM.const_mul_atTop R0
  have one : ∀ x : ℝ × ℝ, age 1 x = x.2 := fun x => by simp [age]
  have back : ∀ v : ℕ → ℝ, (fun j => M j * v j) = fun j => 1 / R * (k j * v j) := fun v => by funext j; simp only [hk]; field_simp
  refine ⟨{ t := fun j => k j / (1 + k j), a := fun j => log (k j / (1 + k j) * T) - m j, m := m, V := fun x j => log ((x.2 + x.1 / k j) / T), median := hm, inside := hk1.eventually end_share, place := ?_, before := ?_, at_it := ?_, after := ?_, gap := ?_ }⟩
  · intro x hx
    filter_upwards [hk1.eventually_gt_atTop 0] with j hj
    have := end_value hj hT hx
    rw [← mul_sub] at this
    have := mul_left_cancel₀ hj.ne' this
    linarith
  · intro x hx h
    rw [one] at h
    rw [back]; exact ((end_less hT hx h).comp hk1).const_mul_atBot (by positivity)
  · intro x hx hxH h
    rw [one] at h
    have h1 := ((end_same hT h).comp hk1).const_mul (1 / R)
    have h2 : 1 / R * (x.1 / T) < 1 / 4 := by
      have h3 : x.1 / T ≤ H / T := div_le_div_of_nonneg_right hxH hT.le
      rw [one_div, inv_mul_lt_iff₀ R0, hR]; have := div_nonneg hH hT.le; linarith
    filter_upwards [h1.eventually (gt_mem_nhds h2), hk1.eventually_gt_atTop 0] with j h4 h5
    refine ⟨log_nonneg ?_, ?_⟩
    · rw [one_le_div hT, h]; have := div_nonneg hx.1 h5.le; linarith
    · have := congrFun (back fun j => log ((x.2 + x.1 / k j) / T)) j
      rw [this]; exact h4.le
  · intro x hx h
    rw [one] at h
    rw [back]; exact ((end_more hT h).comp hk1).const_mul_atTop (by positivity)
  · intro l r ul h1 h2 h3 h
    rw [one] at h
    have hl2 : 0 < l.2 := hT.trans_le h
    have ur : Used r := ⟨ul.1.trans h1, ul.2.1.trans h2, by linarith [ul.2.2]⟩
    obtain ⟨d, hd, h4⟩ : ∃ d > 0, ∀ᶠ b : ℝ in atTop, d ≤ b * log ((r.2 + r.1 / b) / l.2) - b * log ((l.2 + l.1 / b) / l.2) := by
      have g1 := end_same hl2 (x := l) rfl
      rcases h2.eq_or_lt with h5 | h5
      · have h6 : l.1 < r.1 := (lt_of_legal h1 h2 h3).resolve_right (by rw [h5]; exact lt_irrefl _)
        have g2 := end_same hl2 (x := r) h5.symm
        have h7 : 0 < r.1 / l.2 - l.1 / l.2 := sub_pos.2 (div_lt_div_of_pos_right h6 hl2)
        exact ⟨(r.1 / l.2 - l.1 / l.2) / 2, by linarith, ((g2.sub g1).eventually (lt_mem_nhds (half_lt_self h7))).mono fun b hb => hb.le⟩
      · have g3 := (end_more hl2 (x := r) h5).atTop_add g1.neg
        exact ⟨1, one_pos, (g3.eventually_ge_atTop 1).mono fun b hb => by linarith⟩
    refine ⟨1 / R * d, by positivity, ?_⟩
    filter_upwards [hk1.eventually h4, hk1.eventually_gt_atTop 0] with j h5 hj
    have split : ∀ x : ℝ × ℝ, Used x → log ((x.2 + x.1 / k j) / T) = log ((x.2 + x.1 / k j) / l.2) + log (l.2 / T) := fun x hx => by
      rw [← log_mul (ratio_pos hj hl2 hx).ne' (by positivity)]; congr 1; field_simp
    have := congrFun (back fun j => log ((r.2 + r.1 / k j) / T) - log ((l.2 + l.1 / k j) / T)) j
    rw [this, split r ur, split l ul]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    linarith

end Paths

/-! ## The two propositions, for any such laws -/

variable {ι : Type*} [Fintype ι]

/-- If every row keeps a chance and one failure's density grows, the likelihood has no limit. -/
lemma product_grows {n : ι → ℝ} (hn : ∀ i, 0 < n i) {ex : ι → ℝ} (h0 : ∀ i, 0 ≤ ex i) {e : ι} (he : ex e = 1) {f : ι → ℕ → ℝ} {M : ℕ → ℝ} (hM : Tendsto M atTop atTop) (h : ∀ i, ∃ c > 0, ∀ᶠ j in atTop, c * M j ^ ex i ≤ f i j) :
    Tendsto (fun j => ∏ i, f i j ^ n i) atTop atTop := by
  classical
  choose c hc0 hc1 using h
  set A := ∏ i, c i ^ n i with hA
  have hA0 : 0 < A := Finset.prod_pos fun i _ => rpow_pos_of_pos (hc0 i) _
  refine tendsto_atTop_mono' _ ?_ (((tendsto_rpow_atTop (hn e)).comp hM).const_mul_atTop hA0)
  filter_upwards [eventually_all.2 hc1, hM.eventually_ge_atTop 1] with j h1 hb
  have hb0 : 0 < M j := by linarith
  have e1 : ∀ i, 1 ≤ (M j ^ ex i) ^ n i := fun i => one_le_rpow (one_le_rpow hb (h0 i)) (hn i).le
  have h3 : M j ^ n e ≤ ∏ i, (M j ^ ex i) ^ n i := by
    have e2 : (M j ^ ex e) ^ n e = M j ^ n e := by rw [he, rpow_one]
    rw [← e2, ← Finset.mul_prod_erase _ _ (Finset.mem_univ e)]
    refine le_mul_of_one_le_right (by linarith [e1 e]) ?_
    calc (1 : ℝ) = ∏ _i ∈ Finset.univ.erase e, (1 : ℝ) := Finset.prod_const_one.symm
      _ ≤ _ := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun i _ => e1 i
  calc A * M j ^ n e ≤ A * ∏ i, (M j ^ ex i) ^ n i := by gcongr
    _ = ∏ i, (c i * M j ^ ex i) ^ n i := by
        rw [hA, ← Finset.prod_mul_distrib]; exact Finset.prod_congr rfl fun i _ => (mul_rpow (hc0 i).le (rpow_nonneg hb0.le _)).symm
    _ ≤ _ := Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (mul_nonneg (hc0 i).le (rpow_nonneg hb0.le _)) _) fun i _ => rpow_le_rpow (mul_nonneg (hc0 i).le (rpow_nonneg hb0.le _)) (h1 i) (hn i).le

lemma grows_along {W : Watched ι} (hW : W.Legal) (hf : ∃ e r, W.data.row e = .failedAt r) {K : ℕ → Law} {M : ℕ → ℝ} (hK : ∀ j, Peak (K j) (M j)) (hM : Tendsto M atTop atTop) {H t₀ T : ℝ} (hH : ∀ i, big (W.data.row i) ≤ H) (P : Path K M H t₀ T)
    (hs : ∀ i, Suits t₀ T (W.data.row i)) (B : ℝ) : ∃ t ∈ Ioo (0 : ℝ) 1, ∃ j a, B < W.lik (K j) (age t) a 1 := by
  obtain ⟨e, r, he⟩ := hf
  have lim := product_grows hW.data.weights (ex := fun i => (W.data.row i).exact) (fun i => by cases W.data.row i <;> simp [Row.exact]) (e := e) (by rw [he]; rfl) hM fun i =>
    keeps_row hK P (hW.data.rows i) (hH i) (e := W.entry i) (fun l hl => ⟨(hW.entry i l hl).1, (hW.entry i l hl).2.1⟩) (hs i)
  obtain ⟨j, h1, h2⟩ := ((lim.eventually_gt_atTop B).and P.inside).exists
  exact ⟨P.t j, h2, j, P.a j, h1⟩

/-- No upper limit where one age suits every row. -/
theorem laws_no_limit {W : Watched ι} (hW : W.Legal) (hf : ∃ e r, W.data.row e = .failedAt r) {K : ℕ → Law} {M : ℕ → ℝ} (hK : ∀ j, Peak (K j) (M j)) (hM : Tendsto M atTop atTop) {t T : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hT : 0 < T)
    (hs : ∀ i, Suits t T (W.data.row i)) (B : ℝ) : ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ j a, B < W.lik (K j) (age t') a 1 := by
  have at_end : ∀ {W : Watched ι}, W.Legal → (∃ e r, W.data.row e = .failedAt r) → (∀ i, Suits 1 T (W.data.row i)) → ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ j a, B < W.lik (K j) (age t') a 1 := fun {W} hW hf hs => by
    have b0 : ∀ i, 0 ≤ big (W.data.row i) := fun i => by
      have := hW.data.rows i
      cases hr : W.data.row i <;> rw [hr] at this
      · exact this.1
      · exact this.1
      · exact this.1
      · exact this.1.1.trans this.2.1
    obtain ⟨P⟩ := path_end hK hM (H := ∑ i, big (W.data.row i)) (Finset.sum_nonneg fun i _ => b0 i) hT
    exact grows_along hW hf hK hM (fun i => Finset.single_le_sum (f := fun i => big (W.data.row i)) (fun i _ => b0 i) (Finset.mem_univ i)) P hs B
  rcases ht.1.eq_or_lt with h0 | h0
  · have hs' : ∀ i, Suits 1 T (W.swap.data.row i) := fun i => by
      have := suits_swap (hs i); rwa [← h0, sub_zero] at this
    obtain ⟨e, r, he⟩ := hf
    obtain ⟨t', ht', j, a, h1⟩ := at_end (watched_legal_swap hW) ⟨e, r.swap, by simp only [Watched.swap, Data.swap, he, Row.swap]⟩ hs'
    refine ⟨1 - t', ⟨by linarith [ht'.2], by linarith [ht'.1]⟩, j, a, ?_⟩
    have := watched_swap (K := K j) W (1 - t') a 1
    rw [sub_sub_cancel] at this
    rwa [← this]
  rcases ht.2.eq_or_lt with h1 | h1
  · subst h1; exact at_end hW hf hs
  · classical
    obtain ⟨P, _⟩ := path_inside hK hM (∑ i, |big (W.data.row i)|) ⟨h0, h1⟩ hT
    exact grows_along hW hf hK hM (fun i => (le_abs_self _).trans (Finset.single_le_sum (f := fun i => |big (W.data.row i)|) (fun i _ => abs_nonneg _) (Finset.mem_univ i))) P hs B

/-- The likelihood gets as near to 1 as wanted where one age is inside every range, at no end of it. -/
theorem laws_to_one {W : Watched ι} (hW : W.Legal) {K : ℕ → Law} {M : ℕ → ℝ} (hK : ∀ j, Peak (K j) (M j)) (hM : Tendsto M atTop atTop) {t T : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Within t T (W.data.row i)) {B : ℝ} (hB : B < 1) :
    ∃ j a, B < W.lik (K j) (age t) a 1 := by
  classical
  obtain ⟨P, hPt⟩ := path_inside hK hM (∑ i, |big (W.data.row i)|) ht hT
  -- each row has at least something that goes to 1
  have row : ∀ i, ∃ g : ℕ → ℝ, Tendsto g atTop (𝓝 1) ∧ ∀ᶠ j in atTop, g j ≤ given (K j) (age (P.t j)) (P.a j) 1 (W.entry i) (W.data.row i) := fun i => by
    have hR := hW.data.rows i
    have hi := hs i
    have he := hW.entry i
    have plain : ∀ R : Row, R.Legal → ∀ e, ((∀ r, R ≠ .failedBy r) ∨ e = none) → Tendsto (fun j => R.term (K j) (age (P.t j)) (P.a j) 1) atTop (𝓝 1) → ∃ g : ℕ → ℝ, Tendsto g atTop (𝓝 1) ∧ ∀ᶠ j in atTop, g j ≤ given (K j) (age (P.t j)) (P.a j) 1 e R :=
      fun R hR e h h1 => ⟨_, h1, by filter_upwards [P.inside] with j h3 using given_ge h (term_nonneg hR ⟨h3.1.le, h3.2.le⟩ one_pos)⟩
    have between : ∀ {l r : ℝ × ℝ}, Used l → Used r → age t l < T → T < age t r → Tendsto (fun j => cdf (K j) (P.a j) 1 (age (P.t j) r) - cdf (K j) (P.a j) 1 (age (P.t j) l)) atTop (𝓝 1) := fun {l r} ul ur h1 h2 => by
      have := ((chance_after hK P ur h2).const_sub 1).sub (chance_before hK P ul h1)
      rw [sub_zero, sub_zero] at this
      exact this.congr fun j => by ring
    cases hr : W.data.row i with
    | failedAt r => rw [hr] at hi; exact hi.elim
    | running r =>
      rw [hr] at hi hR
      exact plain _ hR _ (.inl fun _ h => by cases h) (by simpa [Row.term] using (chance_before hK P hR hi).const_sub 1)
    | failedBetween l r =>
      rw [hr] at hi hR
      exact plain _ hR _ (.inl fun _ h => by cases h) (between hR.1 ⟨hR.1.1.trans hR.2.1, hR.1.2.1.trans hR.2.2.1, by linarith [hR.1.2.2, hR.2.1, hR.2.2.1]⟩ hi.1 hi.2)
    | failedBy r =>
      rw [hr] at hi hR
      cases hent : W.entry i with
      | none => exact plain _ hR _ (.inr rfl) (by simpa [Row.term] using (chance_after hK P hR hi).const_sub 1)
      | some l =>
        obtain ⟨ul, h, -⟩ := he l hent
        obtain ⟨h1, h2, h3⟩ := h r hr
        rcases lt_or_ge (age t l) T with h4 | h4
        · refine ⟨_, between ul hR h4 hi, ?_⟩
          filter_upwards [P.inside] with j h7
          exact given_ge (e := some l) (R := .failedBetween l r) (.inl fun _ h => by cases h) (term_nonneg (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ ⟨h7.1.le, h7.2.le⟩ one_pos)
        · -- after it: the gap grows
          have pos := fun x (hx : Used x) => age_pos ht hx
          have hlt : age t l < age t r := by
            have a1 : 0 < 1 - t := by linarith [ht.2]
            unfold age
            rcases lt_of_legal h1 h2 h3 with h | h
            · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
            · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
          have hd : 0 < log (age t r) - log (age t l) := sub_pos.2 (log_lt_log (pos l ul) hlt)
          refine ⟨fun j => 1 - exp (-(M j * (log (age t r) - log (age t l)))), by simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (hM.atTop_mul_const hd)).const_sub 1, ?_⟩
          have hH : l.1 ≤ ∑ i, |big (W.data.row i)| := by
            have h5 : |big (W.data.row i)| ≤ ∑ i, |big (W.data.row i)| := Finset.single_le_sum (f := fun i => |big (W.data.row i)|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
            rw [hr] at h5; exact h1.trans ((le_abs_self _).trans h5)
          filter_upwards [found_after hK P ul h1 h2 h3 hH h4, P.place l ul, P.place r hR] with j h5 h6 h7
          · rw [hPt] at h6 h7
            have : P.V r j - P.V l j = log (age t r) - log (age t l) := by linarith
            rw [← this]; exact h5
  choose g g1 g2 using row
  have lim : Tendsto (fun j => ∏ i, g i j ^ W.data.n i) atTop (𝓝 1) := by
    have := tendsto_finsetProd Finset.univ fun i _ => (g1 i).rpow_const (p := W.data.n i) (.inr (hW.data.weights i).le)
    simpa using this
  have pos : ∀ᶠ j in atTop, ∀ i, 0 < g i j := eventually_all.2 fun i => (g1 i).eventually (lt_mem_nhds one_pos)
  obtain ⟨j, h1, h2, h3⟩ := ((lim.eventually (lt_mem_nhds hB)).and (pos.and (eventually_all.2 g2))).exists
  have e : W.lik (K j) (age (P.t j)) (P.a j) 1 = W.lik (K j) (age t) (P.a j) 1 := by rw [hPt j]
  refine ⟨j, P.a j, h1.trans_le ?_⟩
  rw [← e]
  exact Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (h2 i).le _) fun i _ => rpow_le_rpow (h2 i).le (h3 i) (hW.data.weights i).le

/-! ## The Gamma -/

lemma gamma_whole {k : ℝ} (hk : 0 < k) : MeasureTheory.Integrable (fun w => exp (k * w - exp w - log (Gamma k))) ∧ ∫ w, exp (k * w - exp w - log (Gamma k)) = 1 := by
  have g := Surpyval.GeneralLogConcave.log_gamma_law hk
  exact Surpyval.DirectSpacingsFit.of_cdf (h := fun w => k * w - exp w - log (Gamma k)) (fun w => by simpa only [exp_sub _ (log _), exp_log (Gamma_pos_of_pos hk)] using g.density w) g.low g.high

/-- The log of an age from a Gamma of the shape `al` and the rate 1, as a law. With the place `a` the rate is `e^(-a)`. -/
noncomputable def logGamma (al : {x : ℝ // 0 < x}) : Law where
  h w := al.1 * w - exp w - log (Gamma al.1)
  h1 w := al.1 - exp w
  h2 w := -exp w
  smooth := ((contDiff_const.mul contDiff_id).sub contDiff_exp).sub contDiff_const
  d1 w := (((((hasDerivAt_id w).const_mul al.1).sub (hasDerivAt_exp w))).sub_const _).congr_deriv (by simp)
  d2 w := (hasDerivAt_exp w).const_sub al.1
  bends w := neg_neg_of_pos (exp_pos w)
  whole := (gamma_whole al.2).1
  one := (gamma_whole al.2).2

/-- A failure at the age `T` has the density of the log age of a Gamma with the shape `al` and the rate `lam`, at the place `-log lam`. -/
lemma dens_gamma (al : {x : ℝ // 0 < x}) {lam T : ℝ} (hl : 0 < lam) (hT : 0 < T) : dens (logGamma al) (-log lam) 1 T = (lam * T) ^ al.1 * exp (-(lam * T)) / Gamma al.1 := by
  have e : 1 * log T - -log lam = log (lam * T) := by rw [log_mul hl.ne' hT.ne']; ring
  rw [dens, ite_eq_left hT, e, one_mul, Law.phi]
  simp only [logGamma]
  rw [exp_sub, exp_sub, exp_log (Gamma_pos_of_pos al.2), exp_log (mul_pos hl hT), rpow_def_of_pos (mul_pos hl hT), exp_neg, mul_comm al.1]; ring

/-- Its highest density, that of the log age, is `e^(α log α - α) / Γ(α)`. -/
lemma peak_gamma (al : {x : ℝ // 0 < x}) : Peak (logGamma al) (exp (rise al.1)) := by
  have h0 : (logGamma al).h (log al.1) = rise al.1 := by
    simp only [logGamma, rise]; rw [exp_log al.2]
  refine ⟨log al.1, by rw [Law.phi, h0], fun w => ?_⟩
  have h1 : (logGamma al).h1 (log al.1) = 0 := by simp only [logGamma]; rw [exp_log al.2, sub_self]
  have := (logGamma al).tangent (log al.1) w
  rw [h1, zero_mul, add_zero, h0] at this
  exact exp_le_exp.2 this

/-- The shapes 1, 2, 3, ... -/
noncomputable def shapes (j : ℕ) : {x : ℝ // 0 < x} := ⟨(j : ℝ) + 1, by positivity⟩

lemma peaks_grow : Tendsto (fun j => exp (rise (shapes j).1)) atTop atTop :=
  tendsto_exp_atTop.comp (rise_tendsto.comp (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop))

/-- **Proposition 1** of equivalence_ageing.rst for a Gamma, its first statement, with **Proposition 2**: with an exact failure, any censoring and late entry or not, the likelihood has no upper limit if at some share of the clocks, an end included, one combined age `T` suits every row (for a unit
found failed after its entry: `T` is not after the end of that range). Without late entry this is the first condition of Theorem 1. -/
theorem late_entry_no_limit_gamma {W : Watched ι} (hW : W.Legal) (hf : ∃ e r, W.data.row e = .failedAt r) {t T : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Suits t T (W.data.row i)) (B : ℝ) :
    ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ (al : {x : ℝ // 0 < x}) (a : ℝ), B < W.lik (logGamma al) (age t') a 1 := by
  obtain ⟨t', ht', j, a, h⟩ := laws_no_limit hW hf (K := fun j => logGamma (shapes j)) (fun j => peak_gamma _) peaks_grow ht hT hs B
  exact ⟨t', ht', shapes j, a, h⟩

/-- **Proposition 1** of equivalence_ageing.rst for a Gamma, its second statement: with no failure at a known age, but some unit known to have failed, there is no best answer if at some `k` (a share below 1) one age is inside every range, at no end of it. -/
theorem no_failure_no_best_gamma {W : Watched ι} (hW : W.Legal) (hf : ∃ i, KnownFailed (W.data.row i)) {t T : ℝ} (ht : t ∈ Ico (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Within t T (W.data.row i)) :
    ¬∃ t₀ ∈ Ico (0 : ℝ) 1, ∃ (al₀ : {x : ℝ // 0 < x}) (a₀ : ℝ), ∀ t' ∈ Ico (0 : ℝ) 1, ∀ (al : {x : ℝ // 0 < x}) (a : ℝ), W.lik (logGamma al) (age t') a 1 ≤ W.lik (logGamma al₀) (age t₀) a₀ 1 := by
  rintro ⟨t0, ht0, al0, a0, hmax⟩
  have hlt := lik_lt_one (K := logGamma al0) hW hf (fun i r h => by have := hs i; rw [h] at this; exact this) ht0 one_pos (a0 := a0)
  obtain ⟨u, hu, hall⟩ := within_near ht hs
  obtain ⟨j, a, h⟩ := laws_to_one hW (K := fun j => logGamma (shapes j)) (fun j => peak_gamma _) peaks_grow hu hT hall hlt
  exact absurd (hmax u ⟨hu.1.le, hu.2⟩ (shapes j) a) (not_le.2 h)

end Surpyval.EquivalenceGammaNone

#print axioms Surpyval.EquivalenceGammaNone.late_entry_no_limit_gamma
#print axioms Surpyval.EquivalenceGammaNone.no_failure_no_best_gamma
