import SurpyvalProofs.MultistateLawsFamilies

/-!
# Causes with a law each, and windows: no best answer, by laws that all gather at one age

Theorem 25, part 1, of `docs/proofs/multistate.rst`. All the laws are a location and a slope on one axis `y`, the age or its log. Stretched about an age
`τ` inside every window they are other laws of the families, and which cause is first stays as it is.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- If other laws bring every row as near as one likes to a number that it is not above now, and one row is below its number, some of them are better. -/
lemma better_of_lower {m : ℕ} {rows : Fin m → Row K} {F : K → ℝ → ℝ} (hn : ∀ i, 0 < (rows i).n) (hv : ∀ i, 0 < value F (rows i)) {C : Fin m → ℝ}
    (hC : ∀ i, value F (rows i) ≤ C i) (hs : ∃ i, value F (rows i) < C i) {f : ℕ → K → ℝ → ℝ}
    (hf : ∀ i, ∀ c < C i, ∀ᶠ a in atTop, c < value (f a) (rows i)) : ∃ a, lik rows F < lik rows (f a) := by
  obtain ⟨δ, hδ, H⟩ := exists_margin hn hv hC hs
  obtain ⟨a, ha⟩ := (eventually_all.mpr fun i => hf i (C i - δ) (by linarith)).exists
  exact ⟨a, H _ fun i => (ha i).le⟩

variable {c : Clock} {L : K → Law}

/-- The age at which `y` is `w`. -/
noncomputable def back : Clock → ℝ → ℝ
  | .age, w => w
  | .log, w => exp w

lemma back_start (c : Clock) (w : ℝ) : start c < (back c w : EReal) := by
  cases c with
  | age => exact EReal.bot_lt_coe w
  | log => exact EReal.coe_lt_coe_iff.mpr (exp_pos w)

lemma at_back (c : Clock) (w : ℝ) : c.at (back c w) = w := by
  cases c with
  | age => rfl
  | log => exact log_exp w

lemma back_mono (c : Clock) : StrictMono (back c) := by
  cases c with
  | age => exact strictMono_id
  | log => exact exp_strictMono

lemma back_at {x : ℝ} (hx : start c < (x : EReal)) : back c (c.at x) = x := by
  cases c with
  | age => rfl
  | log => exact exp_log (EReal.coe_lt_coe_iff.mp hx)

/-- The laws with the places `a` and the slopes `b`. -/
noncomputable def scales (c : Clock) (L : K → Law) (a b : K → ℝ) : K → ℝ → ℝ := fun k => scaleDens c (L k) (a k) (b k)

/-- The density in `y` of a first failure from `k`. -/
noncomputable def firstY (L : K → Law) (a b : K → ℝ) (k : K) (w : ℝ) : ℝ :=
  b k * (L k).φ (b k * w + a k) * ∏ j ∈ Finset.univ.erase k, (1 - (L j).F (b j * w + a j))

section
variable {a b : K → ℝ}

lemma firstY_continuous (k : K) : Continuous (firstY L a b k) := by
  refine (continuous_const.mul ((L k).continuous_φ.comp (by fun_prop))).mul (continuous_finsetProd _ fun j _ => ?_)
  exact continuous_const.sub ((L j).continuous_F.comp (by fun_prop))

lemma firstY_pos (hb : ∀ k, 0 < b k) (k : K) (w : ℝ) : 0 < firstY L a b k w :=
  mul_pos (mul_pos (hb k) ((L k).φ_pos _)) (Finset.prod_pos fun j _ => sub_pos.mpr ((L j).F_lt_one _))

omit [Fintype K] [DecidableEq K] in
lemma scales_life (hb : ∀ k, 0 < b k) (k : K) : Life (start c) (scales c L a b k) := scale_life (hb k)

lemma scales_first (hb : ∀ k, 0 < b k) (k : K) {x : ℝ} (hx : start c < (x : EReal)) :
    scales c L a b k x * others (scales c L a b) k x = firstY L a b k (c.at x) * pace c x := by
  rw [scales, scaleDens_eq hx, others, firstY]
  rw [Finset.prod_congr rfl fun j _ => show surv (scales c L a b j) x = 1 - (L j).F (b j * c.at x + a j) from scale_surv (hb j) hx]
  ring

/-- The integral of `firstY` from 0. -/
noncomputable def upTo (L : K → Law) (a b : K → ℝ) (k : K) (w : ℝ) : ℝ := ∫ v in (0 : ℝ)..w, firstY L a b k v

lemma upTo_hasDerivAt (k : K) (w : ℝ) : HasDerivAt (upTo L a b k) (firstY L a b k w) w :=
  intervalIntegral.integral_hasDerivAt_right ((firstY_continuous k).intervalIntegrable _ _)
    ((firstY_continuous k).stronglyMeasurableAtFilter _ _) (firstY_continuous k).continuousAt

lemma upTo_mono (hb : ∀ k, 0 < b k) (k : K) : StrictMono (upTo L a b k) :=
  strictMono_of_hasDerivAt_pos (upTo_hasDerivAt k) fun w => firstY_pos hb k w

/-- The laws stretched about `t`: the place `y` goes to `t + s (y - t)`, by the factor `s = 1 / q`. -/
lemma chance_stretch (hb : ∀ k, 0 < b k) {q t : ℝ} (hq : 0 < q) (k : K) {l r : ℝ} (hl : start c < (l : EReal)) (hlr : l ≤ r) :
    chance (scales c L (fun j => a j + b j * (t - q * t)) (fun j => b j * q)) (.within l r k)
      = upTo L a b k (t + q * (c.at r - t)) - upTo L a b k (t + q * (c.at l - t)) := by
  set a' : K → ℝ := fun j => a j + b j * (t - q * t)
  set b' : K → ℝ := fun j => b j * q
  have hb' : ∀ k, 0 < b' k := fun k => mul_pos (hb k) hq
  have hst : ∀ x ∈ Icc l r, start c < (x : EReal) := fun x hx => start_le_of hl hx.1
  have key : ∀ w, firstY L a' b' k w = firstY L a b k (t + q * (w - t)) * q := fun w => by
    have e : ∀ j, b' j * w + a' j = b j * (t + q * (w - t)) + a j := fun j => by simp only [a', b']; ring
    simp only [firstY, e]; simp only [b']; ring
  have hd : ∀ x ∈ uIcc l r, HasDerivAt (fun x => upTo L a b k (t + q * (c.at x - t)))
      (scales c L a' b' k x * others (scales c L a' b') k x) x := fun x hx => by
    rw [uIcc_of_le hlr] at hx
    rw [scales_first hb' k (hst x hx), key]
    refine ((upTo_hasDerivAt k _).comp x ((((at_hasDerivAt (hst x hx)).sub_const t).const_mul q).const_add t)).congr_deriv (by ring)
  have hw : win (l : EReal) r = Ioc l r := by ext y; simp [win]
  simp only [chance]
  rw [hw, ← intervalIntegral.integral_of_le hlr]
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt hd (first_integrable (scales_life hb') k).intervalIntegrable

lemma chance_upTo (hb : ∀ k, 0 < b k) (k : K) {l r : ℝ} (hl : start c < (l : EReal)) (hlr : l ≤ r) :
    chance (scales c L a b) (.within l r k) = upTo L a b k (c.at r) - upTo L a b k (c.at l) := by
  have := chance_stretch (c := c) (L := L) (a := a) hb (t := 0) one_pos k hl hlr
  simpa using this

/-- Far enough out on both sides, nearly all of the first failures from `k` are between. -/
lemma upTo_all (hb : ∀ k, 0 < b k) (k : K) {v : ℝ} (hv : v < chance (scales c L a b) (.within ⊥ ⊤ k)) :
    ∃ n : ℕ, v < upTo L a b k n - upTo L a b k (-n) := by
  have h := scales_life (c := c) (L := L) (a := a) hb
  have hm : Monotone fun n : ℕ => win (back c (-n) : EReal) (back c n) := fun n n' hnn => by
    have hnn' : (n : ℝ) ≤ n' := Nat.cast_le.mpr hnn
    exact win_subset (EReal.coe_le_coe_iff.mpr ((back_mono c).monotone (by linarith))) (EReal.coe_le_coe_iff.mpr ((back_mono c).monotone hnn'))
  have ht := tendsto_setIntegral_of_monotone (f := fun y : ℝ => scales c L a b k y * others (scales c L a b) k y) (μ := volume)
    (fun n => measurable_win _ _) hm (first_integrable h k).integrableOn
  have hU : ⋃ n : ℕ, win (back c (-n) : EReal) (back c n) = late (start c) := by
    ext x
    simp only [mem_iUnion]
    constructor
    · rintro ⟨n, hx⟩; exact (back_start c _).trans hx.1
    · intro hx
      have hx : start c < (x : EReal) := hx
      obtain ⟨n, hn⟩ := exists_nat_gt |c.at x|
      have := abs_lt.mp hn
      refine ⟨n, EReal.coe_lt_coe_iff.mpr ?_, EReal.coe_le_coe_iff.mpr ?_⟩
      · conv_rhs => rw [← back_at hx]
        exact back_mono c this.1
      · conv_lhs => rw [← back_at hx]
        exact ((back_mono c) this.2).le
  have hall : ∫ y in late (start c), scales c L a b k y * others (scales c L a b) k y = chance (scales c L a b) (.within ⊥ ⊤ k) := by
    have e : win ⊥ ⊤ = (univ : Set ℝ) := by ext y; simp [win]
    simp only [chance]
    rw [e, setIntegral_univ]
    exact setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by rw [(h k).zero x (not_lt.mp hx), zero_mul]
  rw [hU, hall] at ht
  obtain ⟨n, hn⟩ := (ht.eventually (lt_mem_nhds hv)).exists
  refine ⟨n, hn.trans_le (le_of_eq ?_)⟩
  have := chance_upTo (c := c) (L := L) (a := a) hb k (back_start c (-n))
    ((back_mono c).monotone (show -(n : ℝ) ≤ n by linarith [Nat.cast_nonneg (α := ℝ) n]))
  rw [at_back, at_back] at this
  exact this

end

/-- What part 1 of Theorem 25 asks of a row: the age `τ` is inside its window, or it was last known to be running before `τ`. No unit entered late, and
no failure is at a known age. -/
def Around (τ : ℝ) (row : Row K) : Prop :=
  row.entry = ⊥ ∧ match row.seen with
    | .at _ _ => False
    | .running y => y < τ
    | .within l r _ => l < τ ∧ (τ : EReal) < r
    | .unknown l r => l < τ ∧ (τ : EReal) < r

/-- A row that says something of when: a unit still running after the start `s`, or a window that is not the whole axis. -/
def Says (s : EReal) (row : Row K) : Prop :=
  match row.seen with
  | .at _ _ => True
  | .running y => s < y
  | .within l r _ => s < l ∨ r < ⊤
  | .unknown l r => s < l ∨ r < ⊤

/-- **Theorem 25, part 1** of multistate.rst. Every law is a location and a slope on one axis, all of the age or all of its log (`c`), each cause with a law of
its own (`L k`). No failure is at a known age and no unit entered after the start. There is an age `τ` inside every window, every unit still running was last
known to be so before `τ`, and some unit was still running after the start or has a window that is not the whole axis. Then there is no best answer. -/
theorem causes_none_stretched [Nonempty K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {τ : ℝ} (hτ : start c < (τ : EReal))
    (hrow : ∀ i, Around τ (rows i)) (hex : ∃ i, Says (start c) (rows i)) : ¬∃ f, Best rows (lawsOf fun k => scaleFamily c (L k)) f := by
  rintro ⟨F, hF, hpos, hbest⟩
  choose a b hb hFe using hF
  obtain rfl : F = scales c L a b := funext hFe
  have h := scales_life (c := c) (L := L) (a := a) hb
  have hun : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
    have := (hrow i).2; rw [e] at this; exact (this.1.trans this.2).le
  have hval : ∀ {F : K → ℝ → ℝ}, (∀ k, Life (start c) (F k)) → ∀ i, value F (rows i) = chance F (rows i).seen := fun h i => by
    rw [value, (hrow i).1, free_bot h, div_one]
  have hv : ∀ i, 0 < value (scales c L a b) (rows i) := value_pos hn (fun i => value_nonneg h (hun i)) hpos
  -- what the rows come near to
  let W : Seen K → ℝ := fun x => match x with
    | .within _ _ k => chance (scales c L a b) (.within ⊥ ⊤ k)
    | _ => 1
  have up : ∀ i, chance (scales c L a b) (rows i).seen ≤ W (rows i).seen ∧
      (Says (start c) (rows i) → chance (scales c L a b) (rows i).seen < W (rows i).seen) := by
    intro i
    have hR := (hrow i).2
    unfold Says
    -- free of all causes only before the start
    have hlt : ∀ x : EReal, start c < x → free (scales c L a b) x < 1 := fun x hx => by
      obtain ⟨k⟩ := ‹Nonempty K›
      rw [free_eq _ k]
      exact lt_of_le_of_lt (mul_le_of_le_one_right ((h k).surv_nonneg _) (others_le_one h k _)) ((h k).surv_lt_one hx)
    cases e : (rows i).seen with
    | «at» y k => rw [e] at hR; exact hR.elim
    | running y => exact ⟨free_le_one h _, fun hx => hlt _ hx⟩
    | within l r k =>
      rw [e] at hR
      refine ⟨within_mono h k bot_le le_top, fun hx => ?_⟩
      simp only [W]
      have e1 := within_split h k (bot_le : ⊥ ≤ l) (le_top : l ≤ ⊤)
      have e2 := within_split h k (hR.1.trans hR.2).le (le_top : r ≤ ⊤)
      have p1 := within_nonneg h k ⊥ l
      have p2 := within_nonneg h k r ⊤
      have pos : ∀ {u v : EReal}, u < v → start c < v → 0 < chance (scales c L a b) (.within u v k) := fun {u v} huv hs => by
        -- up to an age before `⊤`
        obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt huv hs)
        have h3 := within_ge h k (le_of_lt (lt_of_le_of_lt (le_max_left _ _) h1))
        have h4 : surv (scales c L a b k) x < surv (scales c L a b k) u :=
          (h k).surv_lt (lt_of_le_of_lt (le_max_left _ _) h1) (lt_of_le_of_lt (le_max_right _ _) h1)
        have h5 := others_pos h k (EReal.coe_lt_top x)
        exact (mul_pos (sub_pos.mpr h4) h5).trans_le (h3.trans (within_mono h k le_rfl h2.le))
      rcases hx with hx | hx
      · linarith [pos (lt_of_le_of_lt bot_le hx) hx]
      · linarith [pos hx (h k).start]
    | unknown l r =>
      rw [e] at hR
      simp only [W, chance]
      have h1 := free_le_one h l
      have h2 := free_nonneg h r
      refine ⟨by linarith, fun hx => ?_⟩
      rcases hx with hx | hx
      · linarith [hlt l hx]
      · linarith [free_pos h hx]
  -- the laws stretched about `τ`
  set t := c.at τ
  let f : ℕ → K → ℝ → ℝ := fun n => scales c L (fun j => a j + b j * (t - (n + 1) * t)) (fun j => b j * (n + 1))
  have hq : ∀ n : ℕ, (0 : ℝ) < n + 1 := fun n => by positivity
  have hf : ∀ n k, Life (start c) (f n k) := fun n => scales_life fun k => mul_pos (hb k) (hq n)
  have hinf : Tendsto (fun n : ℕ => (n : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have low : ∀ x : ℝ, c.at x < t → Tendsto (fun n : ℕ => t + ((n : ℝ) + 1) * (c.at x - t)) atTop atBot := fun x hx =>
    tendsto_atBot_add_const_left _ _ (hinf.atTop_mul_const_of_neg (by linarith))
  have high : ∀ x : ℝ, t < c.at x → Tendsto (fun n : ℕ => t + ((n : ℝ) + 1) * (c.at x - t)) atTop atTop := fun x hx =>
    tendsto_atTop_add_const_left _ _ (hinf.atTop_mul_const (by linarith))
  have efree : ∀ (n : ℕ) (x : ℝ), start c < (x : EReal) →
      free (f n) x = ∏ k, (1 - (L k).F (b k * (t + ((n : ℝ) + 1) * (c.at x - t)) + a k)) := fun n x hx => by
    refine Finset.prod_congr rfl fun k _ => ?_
    simp only [f, scales]
    rw [scale_surv (mul_pos (hb k) (hq n)) hx]; congr 2; ring
  have free_low : ∀ x : ℝ, x < τ → Tendsto (fun n => free (f n) x) atTop (𝓝 1) := fun x hx => by
    rcases le_or_gt (x : EReal) (start c) with h' | h'
    · have : ∀ n, free (f n) x = 1 := fun n => Finset.prod_eq_one fun k _ => (hf n k).surv_start h'
      simp only [this]; exact tendsto_const_nhds
    · simp only [fun n => efree n x h']
      have : Tendsto (fun n : ℕ => ∏ k, (1 - (L k).F (b k * (t + ((n : ℝ) + 1) * (c.at x - t)) + a k))) atTop (𝓝 (∏ _k : K, (1 - (0 : ℝ)))) :=
        tendsto_finsetProd _ fun k _ => ((L k).bot.comp (tendsto_atBot_add_const_right _ _
          ((low x (at_strict h' hx)).const_mul_atBot (hb k)))).const_sub 1
      simpa using this
  have free_high : ∀ x : ℝ, τ < x → Tendsto (fun n => free (f n) x) atTop (𝓝 0) := fun x hx => by
    have h' : start c < (x : EReal) := hτ.trans (EReal.coe_lt_coe_iff.mpr hx)
    simp only [fun n => efree n x h']
    have : Tendsto (fun n : ℕ => ∏ k, (1 - (L k).F (b k * (t + ((n : ℝ) + 1) * (c.at x - t)) + a k))) atTop (𝓝 (∏ _k : K, (1 - (1 : ℝ)))) :=
      tendsto_finsetProd _ fun k _ => ((L k).top.comp (tendsto_atTop_add_const_right _ _
        ((high x (at_strict hτ hx)).const_mul_atTop (hb k)))).const_sub 1
    simpa using this
  obtain ⟨n, hbetter⟩ := better_of_lower (f := f) (C := fun i => W (rows i).seen) hn hv (fun i => hval h i ▸ (up i).1)
    (hex.imp fun i hi => hval h i ▸ (up i).2 hi) fun i v hv' => by
      have hR := (hrow i).2
      simp only [fun n => hval (hf n) i]
      -- an age of the support on each side of `τ`, inside the window
      have sides : ∀ {l r : EReal}, l < τ → (τ : EReal) < r → ∃ l' r' : ℝ, start c < (l' : EReal) ∧ l < l' ∧ l' < τ ∧ τ < r' ∧ (r' : EReal) < r :=
        fun h1 h2 => by
          obtain ⟨l', h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt h1 hτ)
          obtain ⟨r', h5, h6⟩ := EReal.lt_iff_exists_real_btwn.mp h2
          exact ⟨l', r', lt_of_le_of_lt (le_max_right _ _) h3, lt_of_le_of_lt (le_max_left _ _) h3, EReal.coe_lt_coe_iff.mp h4,
            EReal.coe_lt_coe_iff.mp h5, h6⟩
      cases e : (rows i).seen with
      | «at» y k => rw [e] at hR; exact hR.elim
      | running y => rw [e] at hR hv'; exact (free_low y hR).eventually (lt_mem_nhds hv')
      | within l r k =>
        rw [e] at hR hv'
        obtain ⟨l', r', h0, h1, h2, h3, h4⟩ := sides hR.1 hR.2
        obtain ⟨N, hN⟩ := upTo_all (c := c) (L := L) (a := a) hb k hv'
        filter_upwards [(low l' (at_strict h0 h2)).eventually (eventually_le_atBot (-(N : ℝ))),
          (high r' (at_strict hτ h3)).eventually (eventually_ge_atTop (N : ℝ))] with n h5 h6
        have h7 := (upTo_mono (L := L) (a := a) hb k).monotone h5
        have h8 := (upTo_mono (L := L) (a := a) hb k).monotone h6
        have h9 := chance_stretch (c := c) (L := L) (a := a) hb (t := t) (hq n) k h0 (h2.trans h3).le
        have h10 := within_mono (hf n) k h1.le h4.le
        simp only [f] at h10 ⊢
        rw [h9] at h10
        linarith
      | unknown l r =>
        rw [e] at hR hv'
        obtain ⟨l', r', h0, h1, h2, h3, h4⟩ := sides hR.1 hR.2
        have h5 := (free_low l' h2).sub (free_high r' h3)
        rw [sub_zero] at h5
        filter_upwards [h5.eventually (lt_mem_nhds hv')] with n h6
        have h7 := free_anti (hf n) h1.le
        have h8 := free_anti (hf n) h4.le
        simp only [chance]; linarith
  exact absurd (hbest (f n) fun k => ⟨_, _, mul_pos (hb k) (hq n), rfl⟩) (not_le.mpr hbetter)

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.causes_none_stretched
