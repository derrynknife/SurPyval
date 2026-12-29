import Mathlib
import SurpyvalProofs.EquivalenceBest

/-!
# Two clocks with late entry, and without a failure at a known age

`docs/proofs/equivalence_ageing.rst`, Propositions 1 and 2, for any law of `DirectSpacingsLaw.lean`. One thing serves the Weibull, the LogNormal and the LogLogistic: the log of the chance to live on bends down, so the share that lives on for a further stretch of the log age falls with the age.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceEntry

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceExists Surpyval.EquivalenceNone Surpyval.EquivalenceBest

variable {K : Law} {ι : Type*} [Fintype ι]

/-! ## The chance to live on for a further stretch -/

/-- It falls with the age: `S (w + d) / S w` is not above `S (c + d) / S c` for `c ≤ w`. -/
lemma further_falls {c w d : ℝ} (hcw : c ≤ w) (hd : 0 ≤ d) : K.S (w + d) / K.S w ≤ K.S (c + d) / K.S c := by
  -- the slope of the log of `S` falls
  have dl : ∀ w, HasDerivAt (fun w => log (K.S w)) (-K.phi w / K.S w) w := fun w => (K.hasDerivAt_S w).log (K.S_pos w).ne'
  have anti : Antitone fun w => -K.phi w / K.S w := by
    have dd : ∀ w, ∃ c < 0, HasDerivAt (fun w => -K.phi w / K.S w) c w := fun w => by
      obtain ⟨⟨g', g1, g2⟩, h2⟩ := K.right_second_slope (p := w) (p' := 1)
      refine ⟨_, h2 one_ne_zero, ?_⟩
      have hs : ∀ t : ℝ, HasDerivAt (fun t => w + t * 1) 1 t := fun t => by simpa using ((hasDerivAt_id t).mul_const (1 : ℝ)).const_add w
      have e : g' =ᶠ[𝓝 0] fun t => -K.phi (w + t * 1) / K.S (w + t * 1) := by
        filter_upwards [g1] with t ht
        exact ht.unique (by simpa [Function.comp_def] using (dl (w + t * 1)).comp t (hs t))
      have h3 := g2.congr_of_eventuallyEq e.symm
      have hb : HasDerivAt (fun x => x - w) 1 w := (hasDerivAt_id w).sub_const w
      have h4 := HasDerivAt.comp (h₂ := fun t => -K.phi (w + t * 1) / K.S (w + t * 1)) w (by simpa using h3) hb
      simpa [Function.comp_def] using h4
    refine antitone_of_deriv_nonpos (fun w => (dd w).choose_spec.2.differentiableAt) fun w => ?_
    obtain ⟨c, hc, h⟩ := dd w
    rw [h.deriv]; exact hc.le
  have mono : AntitoneOn (fun w => log (K.S (w + d)) - log (K.S w)) univ := by
    have d1 : ∀ w, HasDerivAt (fun w => log (K.S (w + d)) - log (K.S w)) (-K.phi (w + d) / K.S (w + d) - -K.phi w / K.S w) w := fun w => by
      have h1 : HasDerivAt (fun w => log (K.S (w + d))) (-K.phi (w + d) / K.S (w + d)) w := by
        simpa [Function.comp_def] using (dl (w + d)).comp w ((hasDerivAt_id w).add_const d)
      exact h1.sub (dl w)
    refine antitoneOn_of_deriv_nonpos convex_univ (fun w _ => (d1 w).continuousAt.continuousWithinAt) (fun w _ => (d1 w).differentiableAt.differentiableWithinAt) fun w _ => ?_
    rw [(d1 w).deriv]; exact sub_nonpos.2 (anti (by linarith))
  have h := mono (mem_univ c) (mem_univ w) hcw
  simp only at h
  rw [← log_div (K.S_pos _).ne' (K.S_pos _).ne', ← log_div (K.S_pos _).ne' (K.S_pos _).ne'] at h
  exact (log_le_log_iff (div_pos (K.S_pos _) (K.S_pos _)) (div_pos (K.S_pos _) (K.S_pos _))).1 h

/-- From `c` on, over a stretch of `d` or more. -/
lemma dies_between {c d u w : ℝ} (hu : c ≤ u) (hd : 0 ≤ d) (hw : u + d ≤ w) : 1 - K.S (c + d) / K.S c ≤ (K.F w - K.F u) / K.S u := by
  have h1 : K.S w ≤ K.S (u + d) := by
    have := K.F_strictMono.monotone hw; linarith [K.F_add_S w, K.F_add_S (u + d)]
  have h2 := further_falls (K := K) hu hd
  have h3 : (K.F w - K.F u) / K.S u = 1 - K.S w / K.S u := by
    have := (K.S_pos u).ne'
    rw [eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq this]; linarith [K.F_add_S w, K.F_add_S u]
  have h4 : K.S w / K.S u ≤ K.S (u + d) / K.S u := div_le_div_of_nonneg_right h1 (K.S_pos u).le
  rw [h3]; linarith

/-! ## Rows with an entry -/

/-- The readings at which a unit came under watch, if it came late. -/
structure Watched (ι : Type*) where
  data : Data ι
  entry : ι → Option (ℝ × ℝ)

/-- The chance to be alive at entry. -/
noncomputable def alive (K : Law) (A : ℝ × ℝ → ℝ) (a b : ℝ) : Option (ℝ × ℝ) → ℝ
  | none => 1
  | some e => 1 - cdf K a b (A e)

/-- What a row has, given that the unit was alive at its entry. A unit found failed after a late entry failed between the two. -/
noncomputable def given (K : Law) (A : ℝ × ℝ → ℝ) (a b : ℝ) (e : Option (ℝ × ℝ)) (R : Row) : ℝ :=
  match R, e with
  | .failedBy r, some l => (cdf K a b (A r) - cdf K a b (A l)) / alive K A a b (some l)
  | R, e => R.term K A a b / alive K A a b e

noncomputable def Watched.lik (W : Watched ι) (K : Law) (A : ℝ × ℝ → ℝ) (a b : ℝ) : ℝ := ∏ i, given K A a b (W.entry i) (W.data.row i) ^ W.data.n i

/-- An entry before what is known of the unit; one found failed was so later than its entry on at least one clock. -/
structure Watched.Legal (W : Watched ι) : Prop where
  data : W.data.Legal
  entry : ∀ i l, W.entry i = some l → Used l ∧ (∀ r, W.data.row i = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) ∧ ∀ r, Reached r (W.data.row i) → l.1 ≤ r.1 ∧ l.2 ≤ r.2

lemma alive_le_one (A : ℝ × ℝ → ℝ) (a b : ℝ) (e : Option (ℝ × ℝ)) : 0 < alive K A a b e ∧ alive K A a b e ≤ 1 := by
  cases e with
  | none => exact ⟨one_pos, le_rfl⟩
  | some e => exact ⟨sub_pos.2 (cdf_lt_one _ _ _), by simp only [alive]; linarith [cdf_nonneg (K := K) a b (A e)]⟩

/-- An entry only raises, but for a unit found failed. -/
lemma given_ge {A : ℝ × ℝ → ℝ} {a b : ℝ} {e : Option (ℝ × ℝ)} {R : Row} (h : (∀ r, R ≠ .failedBy r) ∨ e = none) (h0 : 0 ≤ R.term K A a b) : R.term K A a b ≤ given K A a b e R := by
  obtain ⟨h1, h2⟩ := alive_le_one (K := K) A a b e
  have e1 : given K A a b e R = R.term K A a b / alive K A a b e := by
    rcases h with h | h
    · cases R <;> first | rfl | exact absurd rfl (h _)
    · subst h; cases R <;> rfl
  rw [e1]
  exact le_div_self h0 h1 h2

/-- The same as `blows_up` for rows with entries. -/
lemma blows_up' {W : Watched ι} (hW : W.Legal) {e : ι} {r : ℝ × ℝ} (he : W.data.row e = .failedAt r) {t a : ℝ → ℝ}
    (hc : ∀ i, ∃ c > 0, ∀ᶠ b in atTop, c * b ^ (W.data.row i).exact ≤ given K (age (t b)) (a b) b (W.entry i) (W.data.row i)) :
    Tendsto (fun b => W.lik K (age (t b)) (a b) b) atTop atTop := by
  classical
  choose c hc0 hc1 using hc
  set M := ∏ i, c i ^ W.data.n i with hM
  have hn := hW.data.weights
  have hM0 : 0 < M := Finset.prod_pos fun i _ => rpow_pos_of_pos (hc0 i) _
  have lim : Tendsto (fun b : ℝ => M * b ^ W.data.n e) atTop atTop := (tendsto_rpow_atTop (hn e)).const_mul_atTop hM0
  refine tendsto_atTop_mono' _ ?_ lim
  filter_upwards [eventually_all.2 hc1, eventually_ge_atTop 1] with b h1 hb
  have hb0 : 0 < b := by linarith
  have h2 : ∀ i, c i ^ W.data.n i * (b ^ (W.data.row i).exact) ^ W.data.n i ≤ given K (age (t b)) (a b) b (W.entry i) (W.data.row i) ^ W.data.n i := fun i => by
    rw [← mul_rpow (hc0 i).le (rpow_nonneg hb0.le _)]
    exact rpow_le_rpow (mul_nonneg (hc0 i).le (rpow_nonneg hb0.le _)) (h1 i) (hn i).le
  have h3 : b ^ W.data.n e ≤ ∏ i, (b ^ (W.data.row i).exact) ^ W.data.n i := by
    have e1 : ∀ i, 1 ≤ (b ^ (W.data.row i).exact) ^ W.data.n i := fun i =>
      one_le_rpow (one_le_rpow hb (by cases W.data.row i <;> simp [Row.exact])) (hn i).le
    have e2 : (b ^ (W.data.row e).exact) ^ W.data.n e = b ^ W.data.n e := by rw [he]; simp [Row.exact]
    rw [← e2, ← Finset.mul_prod_erase _ _ (Finset.mem_univ e)]
    refine le_mul_of_one_le_right (by linarith [e1 e]) ?_
    calc (1 : ℝ) = ∏ _i ∈ Finset.univ.erase e, (1 : ℝ) := Finset.prod_const_one.symm
      _ ≤ _ := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun i _ => e1 i
  calc M * b ^ W.data.n e ≤ M * ∏ i, (b ^ (W.data.row i).exact) ^ W.data.n i := by gcongr
    _ = ∏ i, c i ^ W.data.n i * (b ^ (W.data.row i).exact) ^ W.data.n i := by rw [hM, Finset.prod_mul_distrib]
    _ ≤ _ := Finset.prod_le_prod₀ (fun i _ => mul_nonneg (rpow_nonneg (hc0 i).le _) (rpow_nonneg (rpow_nonneg hb0.le _) _)) fun i _ => h2 i

/-! ## Proposition 2: a unit found failed after a late entry -/

/-- It is an interval from its entry: `1 - S q / S l`. -/
lemma given_found {A : ℝ × ℝ → ℝ} {a b : ℝ} {l r : ℝ × ℝ} (hl : 0 < A l) (hr : 0 < A r) :
    given K A a b (some l) (.failedBy r) = 1 - K.S (b * log (A r) - a) / K.S (b * log (A l) - a) := by
  have h := (K.S_pos (b * log (A l) - a)).ne'
  have e1 : 1 - K.F (b * log (A l) - a) = K.S (b * log (A l) - a) := by linarith [K.F_add_S (b * log (A l) - a)]
  simp only [given, alive, cdf, ite_eq_left hl, ite_eq_left hr]
  rw [e1, eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq h]
  linarith [K.F_add_S (b * log (A l) - a), K.F_add_S (b * log (A r) - a)]

/-- Its range can be taken from 0: along the paths of Theorem 1 it keeps a chance where the one age `T` is before its end, before its entry or not. -/
lemma found_row {l r : ℝ × ℝ} (hl : Used l) (h1 : l.1 ≤ r.1) (h2 : l.2 ≤ r.2) (h3 : l ≠ r) {t0 : ℝ} {t a : ℝ → ℝ} {T : ℝ} (hT : T ≤ age t0 r)
    (ht : ∀ᶠ b in atTop, t b ∈ Ioo (0 : ℝ) 1)
    (inside : age t0 l ≤ T → ∃ c > 0, ∀ᶠ b in atTop, c * b ^ (Row.failedBetween l r).exact ≤ (Row.failedBetween l r).term K (age (t b)) (a b) b)
    (after : T ≤ age t0 l → ∃ d > 0, ∀ᶠ b in atTop, 0 ≤ b * log (age (t b) l) - a b ∧ b * log (age (t b) l) - a b + d ≤ b * log (age (t b) r) - a b) :
    ∃ c > 0, ∀ᶠ b in atTop, c * b ^ (Row.failedBy r).exact ≤ given K (age (t b)) (a b) b (some l) (.failedBy r) := by
  have ur : Used r := ⟨hl.1.trans h1, hl.2.1.trans h2, by linarith [hl.2.2]⟩
  rcases le_total (age t0 l) T with h | h
  · obtain ⟨c, hc, h4⟩ := inside h
    refine ⟨c, hc, ?_⟩
    filter_upwards [h4, ht, eventually_gt_atTop 0] with b h5 hb hb0
    refine h5.trans ?_
    have h6 : 0 ≤ (Row.failedBetween l r).term K (age (t b)) (a b) b := term_nonneg (R := .failedBetween l r) ⟨hl, h1, h2, h3⟩ ⟨hb.1.le, hb.2.le⟩ hb0
    exact given_ge (e := some l) (R := .failedBetween l r) (.inl (by simp)) h6
  · obtain ⟨d, hd, h4⟩ := after h
    refine ⟨1 - K.S (0 + d) / K.S 0, ?_, ?_⟩
    · refine sub_pos.2 ((div_lt_one (K.S_pos 0)).2 ?_)
      have := K.F_strictMono (show (0 : ℝ) < 0 + d by linarith); linarith [K.F_add_S 0, K.F_add_S (0 + d)]
    · filter_upwards [h4, ht] with b h5 hb
      have hal := age_pos hb hl
      have har := age_pos hb ur
      have h6 := dies_between (K := K) h5.1 hd.le h5.2
      have e1 : 1 - K.F (b * log (age (t b) l) - a b) = K.S (b * log (age (t b) l) - a b) := by linarith [K.F_add_S (b * log (age (t b) l) - a b)]
      simp only [Row.exact, rpow_zero, mul_one, given, alive, cdf, ite_eq_left hal, ite_eq_left har, e1]
      exact h6

/-- **Proposition 2** of equivalence_ageing.rst, along the path at a share between the ends. -/
lemma given_inside {R : Row} (hR : R.Legal) {e : Option (ℝ × ℝ)} (he : ∀ l, e = some l → Used l ∧ ∀ r, R = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) {t T : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1)
    (hT : 0 < T) (hi : Suits t T R) : ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ given K (age t) (b * log T) b e R := by
  have plain : (∀ r, R ≠ .failedBy r) ∨ e = none → ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ given K (age t) (b * log T) b e R := fun h => by
    obtain ⟨c, hc, h4⟩ := inside_row (K := K) hR ht hT hi
    refine ⟨c, hc, ?_⟩
    filter_upwards [h4, eventually_gt_atTop 0] with b h5 hb0
    exact h5.trans (given_ge h (term_nonneg hR ⟨ht.1.le, ht.2.le⟩ hb0))
  cases hrow : R with
  | failedBy r =>
    cases hent : e with
    | none => have := plain (.inr hent); rwa [hrow, hent] at this
    | some l =>
      obtain ⟨ul, h⟩ := he l hent
      obtain ⟨h1, h2, h3⟩ := h r hrow
      rw [hrow] at hi
      have hal := age_pos ht ul
      have hlt : age t l < age t r := by
        have a1 : 0 < 1 - t := by linarith [ht.2]
        unfold age
        rcases lt_of_legal h1 h2 h3 with h | h
        · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
        · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
      refine found_row (t0 := t) (t := fun _ => t) (T := T) ul h1 h2 h3 hi (Eventually.of_forall fun _ => ht) (fun h => ?_) fun h => ?_
      · exact inside_row (K := K) (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ ht hT ⟨h, hi⟩
      · have d0 : 0 < log (age t r) - log (age t l) := sub_pos.2 (log_lt_log hal hlt)
        refine ⟨_, d0, ?_⟩
        filter_upwards [eventually_ge_atTop 1] with b hb
        have h4 := log_le_log hT h
        exact ⟨by nlinarith, by nlinarith⟩
  | _ => exact hrow ▸ plain (.inl (by rw [hrow]; simp))

/-- And along the path to the second clock's end. -/
lemma given_end {R : Row} (hR : R.Legal) {e : Option (ℝ × ℝ)} (he : ∀ l, e = some l → Used l ∧ ∀ r, R = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) {T : ℝ} (hT : 0 < T) (hi : Suits 1 T R) :
    ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ given K (age (b / (1 + b))) (b * log (b / (1 + b) * T)) b e R := by
  have plain : (∀ r, R ≠ .failedBy r) ∨ e = none → ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ given K (age (b / (1 + b))) (b * log (b / (1 + b) * T)) b e R := fun h => by
    obtain ⟨c, hc, h4⟩ := end_row (K := K) hR hT hi
    refine ⟨c, hc, ?_⟩
    filter_upwards [h4, end_share, eventually_gt_atTop 0] with b h5 hb hb0
    exact h5.trans (given_ge h (term_nonneg hR ⟨hb.1.le, hb.2.le⟩ hb0))
  have one : ∀ x : ℝ × ℝ, age 1 x = x.2 := fun x => by simp [age]
  cases hrow : R with
  | failedBy r =>
    cases hent : e with
    | none => have := plain (.inr hent); rwa [hrow, hent] at this
    | some l =>
      obtain ⟨ul, h⟩ := he l hent
      obtain ⟨h1, h2, h3⟩ := h r hrow
      rw [hrow] at hi
      have ur : Used r := ⟨ul.1.trans h1, ul.2.1.trans h2, by linarith [ul.2.2]⟩
      refine found_row (t0 := 1) (T := T) ul h1 h2 h3 hi end_share (fun h => ?_) fun h => ?_
      · exact end_row (K := K) (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ hT ⟨h, hi⟩
      · rw [one] at h
        have hl2 : 0 < l.2 := hT.trans_le h
        -- the two standard values stay apart
        obtain ⟨d, hd, h4⟩ : ∃ d > 0, ∀ᶠ b : ℝ in atTop, d ≤ b * log ((r.2 + r.1 / b) / l.2) - b * log ((l.2 + l.1 / b) / l.2) := by
          have g1 := end_same hl2 (x := l) rfl
          rcases h2.eq_or_lt with h5 | h5
          · have h6 : l.1 < r.1 := (lt_of_legal h1 h2 h3).resolve_right (by rw [h5]; exact lt_irrefl _)
            have g2 := end_same hl2 (x := r) h5.symm
            have h7 : 0 < r.1 / l.2 - l.1 / l.2 := sub_pos.2 (div_lt_div_of_pos_right h6 hl2)
            exact ⟨(r.1 / l.2 - l.1 / l.2) / 2, by linarith, ((g2.sub g1).eventually (lt_mem_nhds (half_lt_self h7))).mono fun b hb => hb.le⟩
          · have g2 := end_more hl2 (x := r) h5
            have g3 := g2.atTop_add g1.neg
            exact ⟨1, one_pos, (g3.eventually_ge_atTop 1).mono fun b hb => by linarith⟩
        refine ⟨d, hd, ?_⟩
        filter_upwards [h4, eventually_gt_atTop 0] with b h5 hb0
        rw [end_value hb0 hT ul, end_value hb0 hT ur]
        have split : ∀ x : ℝ × ℝ, Used x → b * log ((x.2 + x.1 / b) / T) = b * log ((x.2 + x.1 / b) / l.2) + b * log (l.2 / T) := fun x hx => by
          rw [← mul_add, ← log_mul (ratio_pos hb0 hl2 hx).ne' (by positivity)]; congr 2; field_simp
        refine ⟨mul_nonneg hb0.le (log_nonneg ?_), ?_⟩
        · rw [one_le_div hT]; have := div_nonneg ul.1 hb0.le; linarith
        · rw [split l ul, split r ur]; linarith
  | _ => exact hrow ▸ plain (.inl (by rw [hrow]; simp))

/-! ## The clocks change places -/

def Watched.swap (W : Watched ι) : Watched ι := ⟨W.data.swap, fun i => (W.entry i).map Prod.swap⟩

lemma given_swap (t a b : ℝ) (e : Option (ℝ × ℝ)) (R : Row) : given K (age (1 - t)) a b (e.map Prod.swap) R.swap = given K (age t) a b e R := by
  cases R <;> cases e <;> simp only [Row.swap, Option.map_some, Option.map_none, given, alive, Row.term, age_swap]

lemma watched_swap (W : Watched ι) (t a b : ℝ) : W.swap.lik K (age (1 - t)) a b = W.lik K (age t) a b := by
  unfold Watched.lik
  exact Finset.prod_congr rfl fun i _ => by
    change given K (age (1 - t)) a b ((W.entry i).map Prod.swap) (W.data.row i).swap ^ W.data.n i = _
    rw [given_swap]

lemma reached_swap {r : ℝ × ℝ} {R : Row} (h : Reached r R.swap) : Reached r.swap R := by
  cases R <;> simp only [Row.swap, Reached] at h ⊢ <;> first | exact h | (rw [← h, Prod.swap_swap])

lemma watched_legal_swap {W : Watched ι} (hW : W.Legal) : W.swap.Legal where
  data := legal_swap hW.data
  entry i l hl := by
    simp only [Watched.swap, Option.map_eq_some_iff] at hl
    obtain ⟨m, hm, rfl⟩ := hl
    obtain ⟨h1, h2, h3⟩ := hW.entry i m hm
    refine ⟨used_swap h1, fun r hr => ?_, fun r hr => ?_⟩
    · have hr' : (W.data.row i).swap = .failedBy r := hr
      cases hrow : W.data.row i <;> rw [hrow] at hr' <;> simp only [Row.swap, Row.failedBy.injEq, reduceCtorEq] at hr'
      obtain ⟨a1, a2, a3⟩ := h2 _ hrow
      subst hr'
      exact ⟨a2, a1, fun h => a3 (Prod.swap_injective h)⟩
    · have := h3 _ (reached_swap (R := W.data.row i) hr)
      exact ⟨this.2, this.1⟩

/-! ## Proposition 1 -/

/-- **Proposition 1** of equivalence_ageing.rst, its first statement, with **Proposition 2**: with late entry as well, a best answer needs that no share of the clocks, an end included, gives one combined age. If one age `T` suits every row (for a unit found failed: `T` is not after that, whether
it is before its entry or not), the likelihood has no upper limit. -/
theorem late_entry_no_limit {W : Watched ι} (hW : W.Legal) (hf : ∃ e r, W.data.row e = .failedAt r) {t T : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Suits t T (W.data.row i)) (M : ℝ) :
    ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ a b, 0 < b ∧ M < W.lik K (age t') a b := by
  have at_end : ∀ {W : Watched ι}, W.Legal → (∃ e r, W.data.row e = .failedAt r) → (∀ i, Suits 1 T (W.data.row i)) → ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ a b, 0 < b ∧ M < W.lik K (age t') a b := by
    rintro W hW ⟨e, r, he⟩ hs
    have lim := blows_up' (K := K) hW he (t := fun b => b / (1 + b)) (a := fun b => b * log (b / (1 + b) * T)) fun i =>
      given_end (hW.data.rows i) (fun l hl => ⟨(hW.entry i l hl).1, (hW.entry i l hl).2.1⟩) hT (hs i)
    obtain ⟨b, h1, h2⟩ := ((lim.eventually_gt_atTop M).and (eventually_gt_atTop 0)).exists
    exact ⟨b / (1 + b), ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩, _, b, h2, h1⟩
  rcases ht.1.eq_or_lt with h0 | h0
  · have hs' : ∀ i, Suits 1 T (W.swap.data.row i) := fun i => by
      have := suits_swap (hs i); rwa [← h0, sub_zero] at this
    obtain ⟨e, r, he⟩ := hf
    obtain ⟨t', ht', a, b, hb, h1⟩ := at_end (watched_legal_swap hW) ⟨e, r.swap, by simp only [Watched.swap, Data.swap, he, Row.swap]⟩ hs'
    refine ⟨1 - t', ⟨by linarith [ht'.2], by linarith [ht'.1]⟩, a, b, hb, ?_⟩
    have := watched_swap (K := K) W (1 - t') a b
    rw [sub_sub_cancel] at this
    rwa [← this]
  rcases ht.2.eq_or_lt with h1 | h1
  · subst h1; exact at_end hW hf hs
  · obtain ⟨e, r, he⟩ := hf
    have lim := blows_up' (K := K) hW he (t := fun _ => t) (a := fun b => b * log T) fun i =>
      given_inside (hW.data.rows i) (fun l hl => ⟨(hW.entry i l hl).1, (hW.entry i l hl).2.1⟩) ⟨h0, h1⟩ hT (hs i)
    obtain ⟨b, h2, h3⟩ := ((lim.eventually_gt_atTop M).and (eventually_gt_atTop 0)).exists
    exact ⟨t, ⟨h0, h1⟩, _, b, h3, h2⟩

/-- The age `T` is inside the range of what is known of the unit, at no end of it. (A failure at a known age has no inside.) -/
def Within (t T : ℝ) : Row → Prop
  | .failedAt _ => False
  | .running r => age t r < T
  | .failedBy r => T < age t r
  | .failedBetween l r => age t l < T ∧ T < age t r

/-- The unit is known to have failed. -/
def KnownFailed (R : Row) : Prop := ∃ r, Gone r R

lemma given_le_one {R : Row} (hR : R.Legal) (hn : ∀ r, R ≠ .failedAt r) {e : Option (ℝ × ℝ)} (he : ∀ l, e = some l → Used l ∧ (∀ r, R = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) ∧ ∀ r, Reached r R → l.1 ≤ r.1 ∧ l.2 ≤ r.2)
    {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) : 0 ≤ given K (age t) a b e R ∧ given K (age t) a b e R ≤ 1 ∧ (KnownFailed R → given K (age t) a b e R < 1) := by
  obtain ⟨a1, a2⟩ := alive_le_one (K := K) (age t) a b e
  cases R with
  | failedAt r => exact absurd rfl (hn r)
  | running r =>
    have e1 : given K (age t) a b e (.running r) = (1 - cdf K a b (age t r)) / alive K (age t) a b e := by cases e <;> rfl
    rw [e1]
    refine ⟨div_nonneg (sub_nonneg.2 (cdf_lt_one _ _ _).le) a1.le, (div_le_one a1).2 ?_, fun ⟨x, hx⟩ => hx.elim⟩
    cases e with
    | none => simp only [alive]; linarith [cdf_nonneg (K := K) a b (age t r)]
    | some l =>
      have := (he l rfl).2.2 r rfl
      simp only [alive]; linarith [cdf_mono (K := K) (a := a) hb (age_le ht this.1 this.2)]
  | failedBy r =>
    cases e with
    | none =>
      have e1 : given K (age t) a b none (.failedBy r) = cdf K a b (age t r) := by simp [given, alive, Row.term]
      rw [e1]
      exact ⟨cdf_nonneg _ _ _, (cdf_lt_one _ _ _).le, fun _ => cdf_lt_one _ _ _⟩
    | some l =>
      obtain ⟨h1, h2, -⟩ := (he l rfl).2.1 r rfl
      have h3 := cdf_mono (K := K) (a := a) hb (age_le ht h1 h2)
      have h4 := cdf_lt_one (K := K) a b (age t r)
      have h5 : given K (age t) a b (some l) (.failedBy r) < 1 := by
        simp only [given]; rw [div_lt_one a1]; simp only [alive]; linarith
      exact ⟨div_nonneg (sub_nonneg.2 h3) a1.le, h5.le, fun _ => h5⟩
  | failedBetween l r =>
    have e1 : given K (age t) a b e (.failedBetween l r) = (cdf K a b (age t r) - cdf K a b (age t l)) / alive K (age t) a b e := by cases e <;> rfl
    have h3 := cdf_mono (K := K) (a := a) hb (age_le ht hR.2.1 hR.2.2.1)
    have h4 := cdf_lt_one (K := K) a b (age t r)
    have h5 : given K (age t) a b e (.failedBetween l r) < 1 := by
      rw [e1, div_lt_one a1]
      cases e with
      | none => simp only [alive]; linarith [cdf_nonneg (K := K) a b (age t l)]
      | some m =>
        have := (he m rfl).2.2 l rfl
        simp only [alive]; linarith [cdf_mono (K := K) (a := a) hb (age_le ht this.1 this.2)]
    rw [e1] at h5 ⊢
    exact ⟨div_nonneg (sub_nonneg.2 h3) a1.le, h5.le, fun _ => h5⟩

lemma tendsto_F_one : Tendsto K.F atTop (𝓝 1) := by
  have := (Surpyval.EquivalenceModel.tendsto_S K).const_sub 1; rw [sub_zero] at this
  exact this.congr fun w => by linarith [K.F_add_S w]

/-- With `T` inside every range, the chance of each row is at least something that goes to 1 along the path at a share between the ends. -/
lemma within_row {R : Row} (hR : R.Legal) {e : Option (ℝ × ℝ)} (he : ∀ l, e = some l → Used l ∧ (∀ r, R = .failedBy r → l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r) ∧ ∀ r, Reached r R → l.1 ≤ r.1 ∧ l.2 ≤ r.2)
    {t T : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) (hT : 0 < T) (hi : Within t T R) : ∃ g : ℝ → ℝ, Tendsto g atTop (𝓝 1) ∧ ∀ᶠ b in atTop, g b ≤ given K (age t) (b * log T) b e R := by
  have ht' : t ∈ Icc (0 : ℝ) 1 := ⟨ht.1.le, ht.2.le⟩
  have low : ∀ x : ℝ × ℝ, Used x → age t x < T → Tendsto (fun b => cdf K (b * log T) b (age t x)) atTop (𝓝 0) := fun x hx h => by
    have hx0 := age_pos ht hx
    have h1 : log (age t x) - log T < 0 := sub_neg.2 (log_lt_log hx0 h)
    refine (K.tendsto_F.comp (tendsto_id.atTop_mul_const_of_neg h1)).congr fun b => ?_
    simp only [Function.comp, id, cdf, ite_eq_left hx0]; congr 1; ring
  have high : ∀ x : ℝ × ℝ, T < age t x → Tendsto (fun b => cdf K (b * log T) b (age t x)) atTop (𝓝 1) := fun x h => by
    have hx0 := hT.trans h
    have h1 : 0 < log (age t x) - log T := sub_pos.2 (log_lt_log hT h)
    refine ((tendsto_F_one (K := K)).comp (tendsto_id.atTop_mul_const h1)).congr fun b => ?_
    simp only [Function.comp, id, cdf, ite_eq_left hx0]; congr 1; ring
  have term_to : ∀ {R : Row}, R.Legal → Within t T R → Tendsto (fun b => R.term K (age t) (b * log T) b) atTop (𝓝 1) := fun {R} hR hi => by
    cases R with
    | failedAt r => exact hi.elim
    | running r => simpa [Row.term] using (low r hR hi).const_sub 1
    | failedBy r => exact high r hi
    | failedBetween l r => simpa [Row.term] using (high r hi.2).sub (low l hR.1 hi.1)
  have plain : (∀ r, R ≠ .failedBy r) ∨ e = none → ∃ g : ℝ → ℝ, Tendsto g atTop (𝓝 1) ∧ ∀ᶠ b in atTop, g b ≤ given K (age t) (b * log T) b e R := fun h =>
    ⟨_, term_to hR hi, by filter_upwards [eventually_gt_atTop 0] with b hb0 using given_ge h (term_nonneg hR ht' hb0)⟩
  cases hrow : R with
  | failedBy r =>
    cases hent : e with
    | none => have := plain (.inr hent); rwa [hrow, hent] at this
    | some l =>
      obtain ⟨ul, h, -⟩ := he l hent
      obtain ⟨h1, h2, h3⟩ := h r hrow
      rw [hrow] at hi hR
      have hal := age_pos ht ul
      have har : 0 < age t r := hT.trans hi
      rcases lt_or_ge (age t l) T with h4 | h4
      · refine ⟨_, term_to (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ ⟨h4, hi⟩, ?_⟩
        filter_upwards [eventually_gt_atTop 0] with b hb0
        exact given_ge (e := some l) (R := .failedBetween l r) (.inl (by simp)) (term_nonneg (R := .failedBetween l r) ⟨ul, h1, h2, h3⟩ ht' hb0)
      · have hlt : age t l < age t r := by
          have a1 : 0 < 1 - t := by linarith [ht.2]
          unfold age
          rcases lt_of_legal h1 h2 h3 with h | h
          · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
          · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
        set d := log (age t r) - log (age t l) with hd
        have d0 : 0 < d := sub_pos.2 (log_lt_log hal hlt)
        refine ⟨fun b => 1 - K.S (0 + b * d) / K.S 0, ?_, ?_⟩
        · have h5 : Tendsto (fun b : ℝ => 0 + b * d) atTop atTop := by simpa using tendsto_id.atTop_mul_const d0
          simpa using (((Surpyval.EquivalenceModel.tendsto_S K).comp h5).div_const (K.S 0)).const_sub 1
        · filter_upwards [eventually_ge_atTop 0] with b hb0
          have h5 : 0 ≤ b * log (age t l) - b * log T := by have := mul_le_mul_of_nonneg_left (log_le_log hT h4) hb0; linarith
          rw [given_found hal har]
          have h6 := dies_between (K := K) (c := 0) (d := b * d) (u := b * log (age t l) - b * log T) (w := b * log (age t r) - b * log T) h5 (by positivity) (by rw [hd]; linarith)
          have h7 : (K.F (b * log (age t r) - b * log T) - K.F (b * log (age t l) - b * log T)) / K.S (b * log (age t l) - b * log T) = 1 - K.S (b * log (age t r) - b * log T) / K.S (b * log (age t l) - b * log T) := by
            have := (K.S_pos (b * log (age t l) - b * log T)).ne'
            rw [eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq this]; linarith [K.F_add_S (b * log (age t r) - b * log T), K.F_add_S (b * log (age t l) - b * log T)]
          rwa [h7] at h6
  | _ => exact hrow ▸ plain (.inl (by rw [hrow]; simp))

/-- No parameters give every row the chance 1, if some unit is known to have failed. -/
lemma lik_lt_one {W : Watched ι} (hW : W.Legal) (hf : ∃ i, KnownFailed (W.data.row i)) (hn : ∀ i r, W.data.row i ≠ .failedAt r) {t0 a0 b0 : ℝ} (ht0 : t0 ∈ Ico (0 : ℝ) 1) (hb0 : 0 < b0) : W.lik K (age t0) a0 b0 < 1 := by
  have each := fun i => given_le_one (K := K) (a := a0) (hW.data.rows i) (hn i) (hW.entry i) ⟨ht0.1, ht0.2.le⟩ hb0
  obtain ⟨j, hj⟩ := hf
  classical
  rw [Watched.lik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
  have h1 : given K (age t0) a0 b0 (W.entry j) (W.data.row j) ^ W.data.n j < 1 := rpow_lt_one (each j).1 ((each j).2.2 hj) (hW.data.weights j)
  have h2 : ∏ i ∈ Finset.univ.erase j, given K (age t0) a0 b0 (W.entry i) (W.data.row i) ^ W.data.n i ≤ 1 :=
    Finset.prod_le_one₀ (fun i _ => rpow_nonneg (each i).1 _) fun i _ => rpow_le_one (each i).1 (each i).2.1 (hW.data.weights i).le
  have h3 : 0 ≤ ∏ i ∈ Finset.univ.erase j, given K (age t0) a0 b0 (W.entry i) (W.data.row i) ^ W.data.n i := Finset.prod_nonneg fun i _ => rpow_nonneg (each i).1 _
  have h4 : 0 ≤ given K (age t0) a0 b0 (W.entry j) (W.data.row j) ^ W.data.n j := rpow_nonneg (each j).1 _
  nlinarith

/-- An age inside every range at one share below 1 is so at a share between the ends. -/
lemma within_near {W : Watched ι} {t T : ℝ} (ht : t ∈ Ico (0 : ℝ) 1) (hs : ∀ i, Within t T (W.data.row i)) : ∃ u ∈ Ioo (0 : ℝ) 1, ∀ i, Within u T (W.data.row i) := by
  have near : ∀ i, ∀ᶠ u in 𝓝 t, Within u T (W.data.row i) := fun i => by
    have hi := hs i
    cases hrow : W.data.row i with
    | failedAt r => rw [hrow] at hi; exact hi.elim
    | running r => rw [hrow] at hi; exact (cont_age_at r).continuousAt.eventually (gt_mem_nhds hi)
    | failedBy r => rw [hrow] at hi; exact (cont_age_at r).continuousAt.eventually (lt_mem_nhds hi)
    | failedBetween l r =>
      rw [hrow] at hi
      exact ((cont_age_at l).continuousAt.eventually (gt_mem_nhds hi.1)).and ((cont_age_at r).continuousAt.eventually (lt_mem_nhds hi.2))
  have right : ∀ᶠ u in 𝓝[>] t, u ∈ Ioo (0 : ℝ) 1 := by
    filter_upwards [Ioo_mem_nhdsGT ht.2] with u hu using ⟨ht.1.trans_lt hu.1, hu.2⟩
  obtain ⟨u, h1, h2⟩ := (right.and ((eventually_all.2 near).filter_mono nhdsWithin_le_nhds)).exists
  exact ⟨u, h1, h2⟩

/-- **Proposition 1** of equivalence_ageing.rst, its second statement: with no failure at a known age, but some unit known to have failed, there is no best answer if at some `k` (a share below 1) one age is inside every range, at no end of it. Late entry or not. (The page does not name the unit
known to have failed. Without one a clock that stood still can give every row the chance 1.) -/
theorem no_failure_no_best {W : Watched ι} (hW : W.Legal) (hf : ∃ i, KnownFailed (W.data.row i)) {t T : ℝ} (ht : t ∈ Ico (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Within t T (W.data.row i)) :
    ¬∃ t₀ ∈ Ico (0 : ℝ) 1, ∃ a₀ b₀, 0 < b₀ ∧ ∀ t' ∈ Ico (0 : ℝ) 1, ∀ a b, 0 < b → W.lik K (age t') a b ≤ W.lik K (age t₀) a₀ b₀ := by
  rintro ⟨t0, ht0, a0, b0, hb0, hmax⟩
  have hlt := lik_lt_one (K := K) hW hf (fun i r h => by have := hs i; rw [h] at this; exact this) ht0 hb0 (a0 := a0)
  obtain ⟨u, hu, hall⟩ := within_near ht hs
  choose g g1 g2 using fun i => within_row (K := K) (hW.data.rows i) (hW.entry i) hu hT (hall i)
  have lim : Tendsto (fun b => ∏ i, g i b ^ W.data.n i) atTop (𝓝 1) := by
    have := tendsto_finsetProd Finset.univ fun i _ => (g1 i).rpow_const (p := W.data.n i) (.inr (hW.data.weights i).le)
    simpa using this
  have pos : ∀ᶠ b in atTop, ∀ i, 0 < g i b := eventually_all.2 fun i => (g1 i).eventually (lt_mem_nhds one_pos)
  obtain ⟨b, h1, h2, h3, h4⟩ := ((lim.eventually (lt_mem_nhds hlt)).and (pos.and ((eventually_all.2 g2).and (eventually_gt_atTop 0)))).exists
  have h5 : ∏ i, g i b ^ W.data.n i ≤ W.lik K (age u) (b * log T) b :=
    Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (h2 i).le _) fun i _ => rpow_le_rpow (h2 i).le (h3 i) (hW.data.weights i).le
  exact absurd (hmax u ⟨hu.1.le, hu.2⟩ (b * log T) b h4) (not_le.2 (h1.trans_le h5))

end Surpyval.EquivalenceEntry

#print axioms Surpyval.EquivalenceEntry.late_entry_no_limit
#print axioms Surpyval.EquivalenceEntry.no_failure_no_best
