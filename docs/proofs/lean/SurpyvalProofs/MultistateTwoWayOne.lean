import SurpyvalProofs.MultistateTwoWay

/-!
# Two states, each left for the other: gaps of one length

Theorem 9 (b) of `docs/proofs/multistate.rst`.
-/

open Real Set Filter Topology

namespace Surpyval.MultistateTwoWay

/-- The likelihood of gaps of one length in the chances `p = π F` and `q = (1 - π) F` of a move. -/
noncomputable def inChances (g : Gaps) (p q : ℝ) : ℝ := (p ^ g.n12 * (1 - p) ^ g.n11) * (q ^ g.n21 * (1 - q) ^ g.n22)

lemma lik_inChances (g : Gaps) (lam mu : ℝ) : lik (fun _ : Unit => g) lam mu
    = inChances g (lam / (lam + mu) * (1 - exp (-(lam + mu)) ^ g.t)) ((1 - lam / (lam + mu)) * (1 - exp (-(lam + mu)) ^ g.t)) := by
  simp only [lik, likAt, Gaps.chance, inChances, Finset.univ_unique, Finset.prod_singleton]
  ring

/-- The rates that have the chances `p` and `q`. -/
noncomputable def ratesOf (t p q : ℝ) : ℝ × ℝ :=
  (-log (1 - p - q) / t * (p / (p + q)), -log (1 - p - q) / t * (q / (p + q)))

lemma lik_ratesOf {g : Gaps} (ht : 0 < g.t) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p + q < 1) :
    0 ≤ (ratesOf g.t p q).1 ∧ 0 ≤ (ratesOf g.t p q).2 ∧
      lik (fun _ : Unit => g) (ratesOf g.t p q).1 (ratesOf g.t p q).2 = inChances g p q := by
  have hs : 0 ≤ -log (1 - p - q) := by linarith [log_nonpos (by linarith : 0 ≤ 1 - p - q) (by linarith)]
  refine ⟨by simp only [ratesOf]; positivity, by simp only [ratesOf]; positivity, ?_⟩
  rcases eq_or_lt_of_le (add_nonneg hp hq) with h0 | h0
  · have e1 : p = 0 := by linarith
    have e2 : q = 0 := by linarith
    subst e1; subst e2
    rw [lik_inChances]; simp [ratesOf]
  have hs' : 0 < -log (1 - p - q) := by linarith [log_neg (by linarith : 0 < 1 - p - q) (by linarith)]
  have e : (ratesOf g.t p q).1 + (ratesOf g.t p q).2 = -log (1 - p - q) / g.t := by
    simp only [ratesOf]; rw [← mul_add, ← add_div, div_self h0.ne', mul_one]
  have e2 : (ratesOf g.t p q).1 / ((ratesOf g.t p q).1 + (ratesOf g.t p q).2) = p / (p + q) := by
    rw [e]; simp only [ratesOf]; rw [mul_div_cancel_left₀ _ (by positivity)]
  have e3 : exp (-((ratesOf g.t p q).1 + (ratesOf g.t p q).2)) ^ g.t = 1 - p - q := by
    rw [e, power_of_exp, div_mul_cancel₀ _ ht.ne', neg_neg, exp_log (by linarith)]
  rw [lik_inChances, e2, e3]
  congr 1
  · field_simp; ring
  · field_simp; ring

/-- Over all pairs of chances the shares seen are the one best. -/
lemma inChances_lt {g : Gaps} (hg : g.Legal) (h1 : 0 < g.n11 + g.n12) (h2 : 0 < g.n21 + g.n22) {p q : ℝ}
    (hp : p ∈ Icc (0 : ℝ) 1) (hq : q ∈ Icc (0 : ℝ) 1)
    (hne : ¬ (p = g.n12 / (g.n11 + g.n12) ∧ q = g.n21 / (g.n21 + g.n22))) :
    inChances g p q < inChances g (g.n12 / (g.n11 + g.n12)) (g.n21 / (g.n21 + g.n22)) := by
  obtain ⟨-, k11, k12, k21, k22⟩ := hg
  have a := two_shares k12 k11 (by linarith) hp.1 hp.2
  have b := two_shares k21 k22 h2 hq.1 hq.2
  rw [add_comm g.n12] at a
  have pos : ∀ {a b : ℝ}, 0 ≤ a → 0 ≤ b → 0 < a + b → 0 < (a / (a + b)) ^ a * (1 - a / (a + b)) ^ b := fun {a b} ha hb hab => by
    have e : 1 - a / (a + b) = b / (a + b) := by field_simp; ring
    rw [e]
    refine mul_pos ?_ ?_
    · rcases eq_or_lt_of_le ha with h | h
      · simp [← h]
      · positivity
    · rcases eq_or_lt_of_le hb with h | h
      · simp [← h]
      · positivity
  have pa := pos k12 k11 (by linarith)
  rw [add_comm g.n12] at pa
  have pb := pos k21 k22 h2
  have na : 0 ≤ p ^ g.n12 * (1 - p) ^ g.n11 := mul_nonneg (rpow_nonneg hp.1 _) (rpow_nonneg (by linarith [hp.2]) _)
  have nb : 0 ≤ q ^ g.n21 * (1 - q) ^ g.n22 := mul_nonneg (rpow_nonneg hq.1 _) (rpow_nonneg (by linarith [hq.2]) _)
  unfold inChances
  by_cases h : p = g.n12 / (g.n11 + g.n12)
  · have hq' : q ≠ g.n21 / (g.n21 + g.n22) := fun h' => hne ⟨h, h'⟩
    rw [← h]
    rw [← h] at pa
    exact mul_lt_mul_of_pos_left (b.2 hq') pa
  · exact lt_of_lt_of_le (lt_of_le_of_lt (mul_le_mul_of_nonneg_left b.1 na) (mul_lt_mul_of_pos_right (a.2 h) pb)) le_rfl

/-- Between any chances and the shares seen the likelihood is higher than at the first. -/
lemma inChances_toward {g : Gaps} (hg : g.Legal) (h1 : 0 < g.n11 + g.n12) (h2 : 0 < g.n21 + g.n22) {p q : ℝ}
    (hp : p ∈ Icc (0 : ℝ) 1) (hq : q ∈ Icc (0 : ℝ) 1)
    (hne : ¬ (p = g.n12 / (g.n11 + g.n12) ∧ q = g.n21 / (g.n21 + g.n22))) {e : ℝ} (he : e ∈ Ioo (0 : ℝ) 1) :
    inChances g p q < inChances g ((1 - e) * p + e * (g.n12 / (g.n11 + g.n12)))
      ((1 - e) * q + e * (g.n21 / (g.n21 + g.n22))) := by
  have hlt := inChances_lt hg h1 h2 hp hq hne
  obtain ⟨-, k11, k12, k21, k22⟩ := hg
  set P := g.n12 / (g.n11 + g.n12)
  set Q := g.n21 / (g.n21 + g.n22)
  have hP : P ∈ Icc (0 : ℝ) 1 := ⟨by positivity, (div_le_one h1).mpr (by linarith)⟩
  have hQ : Q ∈ Icc (0 : ℝ) 1 := ⟨by positivity, (div_le_one h2).mpr (by linarith)⟩
  have nn : ∀ {x z : ℝ}, x ∈ Icc (0 : ℝ) 1 → z ∈ Icc (0 : ℝ) 1 → 0 ≤ inChances g x z := fun hx hz =>
    mul_nonneg (mul_nonneg (rpow_nonneg hx.1 _) (rpow_nonneg (by linarith [hx.2]) _))
      (mul_nonneg (rpow_nonneg hz.1 _) (rpow_nonneg (by linarith [hz.2]) _))
  have hpos : 0 < inChances g P Q := lt_of_le_of_lt (nn hp hq) hlt
  have he' : 0 ≤ 1 - e := by linarith [he.2]
  have hmean : inChances g p q ^ (1 - e) * inChances g P Q ^ e ≤ inChances g ((1 - e) * p + e * P) ((1 - e) * q + e * Q) := by
    have r : ∀ {x : ℝ}, 0 ≤ x → ∀ n : ℝ, 0 ≤ x ^ n := fun hx n => rpow_nonneg hx n
    have p' : 0 ≤ 1 - p := by linarith [hp.2]
    have q' : 0 ≤ 1 - q := by linarith [hq.2]
    have P' : 0 ≤ 1 - P := by linarith [hP.2]
    have Q' : 0 ≤ 1 - Q := by linarith [hQ.2]
    have m1 := mean_pow hp.1 hP.1 he' he.1.le (by ring) k12
    have m2 := mean_pow p' P' he' he.1.le (by ring) k11
    have m3 := mean_pow hq.1 hQ.1 he' he.1.le (by ring) k21
    have m4 := mean_pow q' Q' he' he.1.le (by ring) k22
    have e2 : (1 - e) * (1 - p) + e * (1 - P) = 1 - ((1 - e) * p + e * P) := by ring
    have e4 : (1 - e) * (1 - q) + e * (1 - Q) = 1 - ((1 - e) * q + e * Q) := by ring
    rw [e2] at m2; rw [e4] at m4
    have z : ∀ {x z : ℝ} (n : ℝ), 0 ≤ x → 0 ≤ z → 0 ≤ (x ^ n) ^ (1 - e) * (z ^ n) ^ e := fun n hx hz =>
      mul_nonneg (r (r hx n) _) (r (r hz n) _)
    have M := mul_le_mul (mul_le_mul m1 m2 (z _ p' P') (le_trans (z _ hp.1 hP.1) m1))
      (mul_le_mul m3 m4 (z _ q' Q') (le_trans (z _ hq.1 hQ.1) m3)) (mul_nonneg (z _ hq.1 hQ.1) (z _ q' Q'))
      (mul_nonneg (le_trans (z _ hp.1 hP.1) m1) (le_trans (z _ p' P') m2))
    refine le_trans (le_of_eq ?_) M
    unfold inChances
    rw [mul_rpow (mul_nonneg (r hp.1 _) (r p' _)) (mul_nonneg (r hq.1 _) (r q' _)), mul_rpow (r hp.1 _) (r p' _),
      mul_rpow (r hq.1 _) (r q' _), mul_rpow (mul_nonneg (r hP.1 _) (r P' _)) (mul_nonneg (r hQ.1 _) (r Q' _)),
      mul_rpow (r hP.1 _) (r P' _), mul_rpow (r hQ.1 _) (r Q' _)]
    ring
  rcases eq_or_lt_of_le (nn hp hq) with h0 | h0
  · -- no factor is 0 between, as none is at the shares seen
    rw [← h0]
    have hf : ∀ {x X n : ℝ}, 0 ≤ x → 0 ≤ X → 0 < X ^ n → 0 ≤ n → 0 < ((1 - e) * x + e * X) ^ n := fun {x X n} hx hX hXn hn => by
      rcases eq_or_lt_of_le hX with h | h
      · rw [← h] at hXn
        have : n = 0 := by
          by_contra hn'
          rw [zero_rpow hn'] at hXn
          exact lt_irrefl _ hXn
        simp [this]
      · exact rpow_pos_of_pos (by nlinarith [mul_nonneg he' hx, mul_pos he.1 h]) _
    have nz : ∀ {x n : ℝ}, 0 ≤ x → x ^ n ≠ 0 → 0 < x ^ n := fun hx h => lt_of_le_of_ne (rpow_nonneg hx _) (Ne.symm h)
    have hne' := hpos.ne'
    unfold inChances at hne' ⊢
    simp only [ne_eq, mul_eq_zero, not_or] at hne'
    have e2 : 1 - ((1 - e) * p + e * P) = (1 - e) * (1 - p) + e * (1 - P) := by ring
    have e4 : 1 - ((1 - e) * q + e * Q) = (1 - e) * (1 - q) + e * (1 - Q) := by ring
    rw [e2, e4]
    exact mul_pos
      (mul_pos (hf hp.1 hP.1 (nz hP.1 hne'.1.1) k12)
        (hf (by linarith [hp.2]) (by linarith [hP.2]) (nz (by linarith [hP.2]) hne'.1.2) k11))
      (mul_pos (hf hq.1 hQ.1 (nz hQ.1 hne'.2.1) k21)
        (hf (by linarith [hq.2]) (by linarith [hQ.2]) (nz (by linarith [hQ.2]) hne'.2.2) k22))
  · refine lt_of_lt_of_le ?_ hmean
    calc inChances g p q = inChances g p q ^ (1 - e) * inChances g p q ^ e := by rw [← rpow_add h0]; simp
      _ < _ := mul_lt_mul_of_pos_left (rpow_lt_rpow h0.le hlt he.1) (rpow_pos_of_pos h0 _)

/-- The rates are those of their chances. -/
lemma ratesOf_chances {t : ℝ} (ht : 0 < t) {l m : ℝ} (hl : 0 ≤ l) (hm : 0 ≤ m) :
    ratesOf t (l / (l + m) * (1 - exp (-(l + m)) ^ t)) ((1 - l / (l + m)) * (1 - exp (-(l + m)) ^ t)) = (l, m) := by
  rcases eq_or_lt_of_le (add_nonneg hl hm) with h | h
  · have e1 : l = 0 := by linarith
    have e2 : m = 0 := by linarith
    subst e1; subst e2; simp [ratesOf]
  have hF : 1 - exp (-(l + m)) ^ t ≠ 0 := by
    rw [power_of_exp]
    have : exp (-((l + m) * t)) < 1 := exp_lt_one_iff.mpr (by nlinarith [mul_pos h ht])
    linarith
  have e : l / (l + m) * (1 - exp (-(l + m)) ^ t) + (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ t)
      = 1 - exp (-(l + m)) ^ t := by ring
  have e' : 1 - l / (l + m) * (1 - exp (-(l + m)) ^ t) - (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ t)
      = exp (-(l + m)) ^ t := by ring
  simp only [ratesOf]
  rw [e, e', mul_div_cancel_right₀ _ hF, mul_div_cancel_right₀ _ hF, power_of_exp, log_exp]
  ext
  · field_simp
  · field_simp; ring

/-- Rates that do not have the shares seen are no top. -/
lemma top_has_shares {g : Gaps} (hg : g.Legal) (h1 : 0 < g.n11 + g.n12) (h2 : 0 < g.n21 + g.n22) {l m : ℝ}
    (htop : IsTop (fun _ : Unit => g) l m) :
    l / (l + m) * (1 - exp (-(l + m)) ^ g.t) = g.n12 / (g.n11 + g.n12) ∧
      (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ g.t) = g.n21 / (g.n21 + g.n22) := by
  obtain ⟨hl, hm, htop⟩ := htop
  by_contra hne
  obtain ⟨-, hy, hs⟩ := likAt_of_rates (fun _ : Unit => g) hl hm
  have hrates := ratesOf_chances hg.1 hl hm
  have hlik := lik_inChances g l m
  have hF := pow_mem ⟨hy.1.le, hy.2⟩ hg.1
  have hFpos := rpow_pos_of_pos hy.1 g.t
  have hsum : l / (l + m) * (1 - exp (-(l + m)) ^ g.t) + (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ g.t) < 1 := by
    linarith
  have hp : l / (l + m) * (1 - exp (-(l + m)) ^ g.t) ∈ Icc (0 : ℝ) 1 :=
    ⟨mul_nonneg hs.1 (by linarith [hF.2]), by nlinarith [hs.1, hs.2, hF.1, hF.2]⟩
  have hq : (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ g.t) ∈ Icc (0 : ℝ) 1 :=
    ⟨mul_nonneg (by linarith [hs.2]) (by linarith [hF.2]), by nlinarith [hs.1, hs.2, hF.1, hF.2]⟩
  generalize l / (l + m) * (1 - exp (-(l + m)) ^ g.t) = p at *
  generalize (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ g.t) = q at *
  have hP : 0 ≤ g.n12 / (g.n11 + g.n12) := div_nonneg hg.2.2.1 h1.le
  have hQ : 0 ≤ g.n21 / (g.n21 + g.n22) := div_nonneg hg.2.2.2.1 h2.le
  have htow := fun e he => inChances_toward hg h1 h2 hp hq hne (e := e) he
  set P := g.n12 / (g.n11 + g.n12)
  set Q := g.n21 / (g.n21 + g.n22)
  -- the way towards the shares seen, in the rates
  set a : ℝ → ℝ := fun e => (1 - e) * p + e * P
  set b : ℝ → ℝ := fun e => (1 - e) * q + e * Q
  have ha : Tendsto a (𝓝[>] 0) (𝓝 p) := by
    have : Continuous a := by fun_prop
    simpa [a] using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  have hb : Tendsto b (𝓝[>] 0) (𝓝 q) := by
    have : Continuous b := by fun_prop
    simpa [b] using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  have h01 : ∀ᶠ e : ℝ in 𝓝[>] 0, e ∈ Ioo (0 : ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have hab : ∀ᶠ e : ℝ in 𝓝[>] 0, 0 ≤ a e ∧ 0 ≤ b e ∧ a e + b e < 1 := by
    filter_upwards [h01, (ha.add hb).eventually (gt_mem_nhds hsum)] with e he h
    exact ⟨add_nonneg (mul_nonneg (by linarith [he.2]) hp.1) (mul_nonneg he.1.le hP),
      add_nonneg (mul_nonneg (by linarith [he.2]) hq.1) (mul_nonneg he.1.le hQ), h⟩
  have hlog : Tendsto (fun e => -log (1 - a e - b e) / g.t) (𝓝[>] 0) (𝓝 (-log (1 - p - q) / g.t)) :=
    ((((tendsto_const_nhds.sub ha).sub hb).log (by linarith : 1 - p - q ≠ 0)).neg).div_const _
  have hway : Tendsto (fun e => ratesOf g.t (a e) (b e)) (𝓝[>] 0) (𝓝 (l, m)) := by
    rw [← hrates]
    rcases eq_or_lt_of_le (add_nonneg hp.1 hq.1) with h0 | h0
    · have e1 : p = 0 := by linarith [hp.1, hq.1]
      have e2 : q = 0 := by linarith [hp.1, hq.1]
      have hz : ratesOf g.t p q = (0, 0) := by simp [ratesOf, e1, e2]
      have hz' : -log (1 - p - q) / g.t = 0 := by simp [e1, e2]
      rw [hz]
      rw [hz'] at hlog
      have hs0 : ∀ᶠ e : ℝ in 𝓝[>] 0, 0 ≤ -log (1 - a e - b e) / g.t := by
        filter_upwards [hab] with e he
        exact div_nonneg (by linarith [log_nonpos (by linarith : 0 ≤ 1 - a e - b e) (by linarith)]) hg.1.le
      have hsh : ∀ u v : ℝ, 0 ≤ u → 0 ≤ v → u / (u + v) ∈ Icc (0 : ℝ) 1 := fun u v hu hv => by
        refine ⟨by positivity, div_le_one_of_le₀ (by linarith) (by linarith)⟩
      refine Tendsto.prodMk_nhds ?_ ?_
      · refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlog ?_ ?_
        · filter_upwards [hab, hs0] with e he h using mul_nonneg h (hsh _ _ he.1 he.2.1).1
        · filter_upwards [hab, hs0] with e he h using mul_le_of_le_one_right h (hsh _ _ he.1 he.2.1).2
      · refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlog ?_ ?_
        · filter_upwards [hab, hs0] with e he h using mul_nonneg h (div_nonneg he.2.1 (by linarith))
        · filter_upwards [hab, hs0] with e he h using mul_le_of_le_one_right h
            (div_le_one_of_le₀ (by linarith) (by linarith))
    · exact (hlog.mul (ha.div (ha.add hb) h0.ne')).prodMk_nhds (hlog.mul (hb.div (ha.add hb) h0.ne'))
  obtain ⟨e, ⟨he, h3, h4, h5⟩, h6⟩ := ((h01.and hab).and (hway.eventually htop)).exists
  obtain ⟨r1, r2, r3⟩ := lik_ratesOf hg.1 h3 h4 h5
  have := h6 r1 r2
  rw [r3, hlik] at this
  exact absurd (htow e he) (not_lt.mpr this)

/-- **Theorem 9 (b)** of multistate.rst. Let all gaps have one length, some starting in each state. There are best rates exactly if the share of
the units in the first state found in the second and the share of those in the second found in the first add to less than 1; and
then nothing else is a top. -/
theorem two_way_one_length {g : Gaps} (hg : g.Legal) (h1 : 0 < g.n11 + g.n12) (h2 : 0 < g.n21 + g.n22) :
    ((∃ lam mu, IsBest (fun _ : Unit => g) lam mu) ↔ g.n12 / (g.n11 + g.n12) + g.n21 / (g.n21 + g.n22) < 1) ∧
      ∀ lam mu, IsBest (fun _ : Unit => g) lam mu → ∀ l m, IsTop (fun _ : Unit => g) l m → l = lam ∧ m = mu := by
  have htop : ∀ {lam mu}, IsBest (fun _ : Unit => g) lam mu → IsTop (fun _ : Unit => g) lam mu := fun h =>
    ⟨h.1, h.2.1, Eventually.of_forall fun r h3 h4 => h.2.2 _ _ h3 h4⟩
  refine ⟨⟨?_, fun h => ?_⟩, fun lam mu hb l m ht => ?_⟩
  · rintro ⟨lam, mu, hb⟩
    obtain ⟨e1, e2⟩ := top_has_shares hg h1 h2 (htop hb)
    rw [← e1, ← e2]
    linarith [rpow_pos_of_pos (exp_pos (-(lam + mu))) g.t]
  · have hP : 0 ≤ g.n12 / (g.n11 + g.n12) := div_nonneg hg.2.2.1 h1.le
    have hQ : 0 ≤ g.n21 / (g.n21 + g.n22) := div_nonneg hg.2.2.2.1 h2.le
    obtain ⟨r1, r2, r3⟩ := lik_ratesOf hg.1 hP hQ h
    refine ⟨_, _, r1, r2, fun l m hl hm => ?_⟩
    rw [r3, lik_inChances]
    obtain ⟨-, hy, hs⟩ := likAt_of_rates (fun _ : Unit => g) hl hm
    have hF := pow_mem ⟨hy.1.le, hy.2⟩ hg.1
    set p := l / (l + m) * (1 - exp (-(l + m)) ^ g.t)
    set q := (1 - l / (l + m)) * (1 - exp (-(l + m)) ^ g.t)
    by_cases hne : p = g.n12 / (g.n11 + g.n12) ∧ q = g.n21 / (g.n21 + g.n22)
    · rw [← hne.1, ← hne.2]
    · refine (inChances_lt hg h1 h2 ⟨mul_nonneg hs.1 (by linarith [hF.2]), ?_⟩
        ⟨mul_nonneg (by linarith [hs.2]) (by linarith [hF.2]), ?_⟩ hne).le
      · nlinarith [hs.1, hs.2, hF.1, hF.2]
      · nlinarith [hs.1, hs.2, hF.1, hF.2]
  · obtain ⟨a1, a2⟩ := top_has_shares hg h1 h2 (htop hb)
    obtain ⟨b1, b2⟩ := top_has_shares hg h1 h2 ht
    have ea := ratesOf_chances hg.1 hb.1 hb.2.1
    have eb := ratesOf_chances hg.1 ht.1 ht.2.1
    rw [a1, a2] at ea
    rw [b1, b2, ea] at eb
    exact ⟨(congrArg Prod.fst eb).symm, (congrArg Prod.snd eb).symm⟩

end Surpyval.MultistateTwoWay

#print axioms Surpyval.MultistateTwoWay.two_way_one_length
