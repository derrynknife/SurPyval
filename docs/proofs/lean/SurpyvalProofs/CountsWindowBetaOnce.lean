import SurpyvalProofs.CountsWindowBetaIff

/-!
# Units all looked at once, under a BetaGeometric

Theorem 26a of `docs/proofs/counts.rst`: all rows have the same window `[e, d]` with an end, and each says `[e, m]` or `[m + 1, d]`. The likelihood then depends on the chance `p` of `[e, m]` alone.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowBetaOnce

open CountsDefinitions CountsLaws CountsWindowNegBin CountsWindowBeta CountsWindowBetaIff CountsOneNumber

/-! ## Which of two sequences of masses has more of it early -/

lemma later_more {f g a b : ℕ → ℝ} (f0 : ∀ y, 0 < f y) (g0 : ∀ y, 0 < g y) (hf : ∀ y, f (y + 1) = a y * f y) (hg : ∀ y, g (y + 1) = b y * g y) (ha : ∀ y, 0 ≤ a y) (hab : ∀ y, a y < b y) {z y : ℕ} (h : z < y) : f y * g z < g y * f z := by
  induction y, h using Nat.le_induction with
  | base => rw [hf, hg]; have := mul_pos (f0 z) (g0 z); nlinarith [hab z]
  | succ y _ ih =>
    rw [hf, hg]
    calc a y * f y * g z = a y * (f y * g z) := by ring
      _ ≤ a y * (g y * f z) := mul_le_mul_of_nonneg_left ih.le (ha y)
      _ < b y * (g y * f z) := mul_lt_mul_of_pos_right (hab y) (mul_pos (g0 y) (f0 z))
      _ = b y * g y * f z := by ring

/-- The part of the masses that is in `[e, m]`. -/
noncomputable def early (e m d : ℕ) (f : ℕ → ℝ) : ℝ := (∑ y ∈ Finset.Icc e m, f y) / ∑ y ∈ Finset.Icc e d, f y

variable {e m d : ℕ}

lemma sum_split (hem : e ≤ m) (hmd : m < d) (f : ℕ → ℝ) : ∑ y ∈ Finset.Icc e d, f y = ∑ y ∈ Finset.Icc e m, f y + ∑ y ∈ Finset.Icc (m + 1) d, f y := by
  have e2 : Finset.Icc e d = Finset.Icc e m ∪ Finset.Icc (m + 1) d := by ext y; simp only [Finset.mem_Icc, Finset.mem_union]; omega
  rw [e2, Finset.sum_union (Finset.disjoint_left.mpr fun y hy hy' => by have := (Finset.mem_Icc.mp hy).2; have := (Finset.mem_Icc.mp hy').1; omega)]

lemma early_falls (hem : e ≤ m) (hmd : m < d) {f g a b : ℕ → ℝ} (f0 : ∀ y, 0 < f y) (g0 : ∀ y, 0 < g y) (hf : ∀ y, f (y + 1) = a y * f y) (hg : ∀ y, g (y + 1) = b y * g y) (ha : ∀ y, 0 ≤ a y) (hab : ∀ y, a y < b y) : early e m d g < early e m d f := by
  have pos : ∀ {h : ℕ → ℝ}, (∀ y, 0 < h y) → 0 < ∑ y ∈ Finset.Icc e d, h y := fun h => Finset.sum_pos (fun y _ => h y) ⟨e, Finset.left_mem_Icc.mpr (by omega)⟩
  unfold early
  rw [div_lt_div_iff₀ (pos g0) (pos f0), sum_split hem hmd g, sum_split hem hmd f]
  have key : (∑ y ∈ Finset.Icc (m + 1) d, f y) * ∑ z ∈ Finset.Icc e m, g z < (∑ y ∈ Finset.Icc (m + 1) d, g y) * ∑ z ∈ Finset.Icc e m, f z := by
    rw [Finset.sum_mul_sum, Finset.sum_mul_sum]
    refine Finset.sum_lt_sum_of_nonempty ⟨d, Finset.mem_Icc.mpr ⟨hmd, le_rfl⟩⟩ fun y hy => Finset.sum_lt_sum_of_nonempty ⟨e, Finset.left_mem_Icc.mpr hem⟩ fun z hz => ?_
    exact later_more f0 g0 hf hg ha hab (by have := (Finset.mem_Icc.mp hy).1; have := (Finset.mem_Icc.mp hz).2; omega)
  nlinarith

/-! ## The chance `p` of `[e, m]` -/

/-- The chance of `[e, m]` in the window `[e, d]`. -/
noncomputable def pOf (e m d : ℕ) (x : ℝ × ℝ) : ℝ := early e m d (betaLaw x.1 x.2)

/-- The masses grow from `y` to `y + 1` by this factor. -/
noncomputable def ratio (α β : ℝ) (y : ℕ) : ℝ := (β + y) / (α + β + y + 1)

lemma law_step {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (y : ℕ) : betaLaw α β (y + 1) = ratio α β y * betaLaw α β y := by
  rw [betaLaw_eq ha hb]; unfold CountsTrials.byTrials
  rw [one_sub_rho ha hb, one_sub_rho ha hb, Finset.prod_range_succ]
  unfold ratio rho; push_cast
  have : 0 < α + β + (y : ℝ) := by positivity
  have h2 : α + β + ((y : ℝ) + 1) = α + β + y + 1 := by ring
  rw [h2]; field_simp

lemma ratio_mem {α β : ℝ} (ha : 0 < α) (hb : 0 < β) (y : ℕ) : 0 < ratio α β y ∧ ratio α β y < 1 := by
  unfold ratio; exact ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

lemma ratio_rises {α β β' : ℝ} (ha : 0 < α) (hb : 0 < β) (h : β < β') (y : ℕ) : ratio α β y < ratio α β' y := by
  unfold ratio
  have : 0 < β' := hb.trans h
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  nlinarith

lemma pOf_anti (hem : e ≤ m) (hmd : m < d) {α β β' : ℝ} (ha : 0 < α) (hb : 0 < β) (h : β < β') : pOf e m d (α, β') < pOf e m d (α, β) :=
  early_falls hem hmd (betaLaw_law ha hb).pos (betaLaw_law ha (hb.trans h)).pos (law_step ha hb) (law_step ha (hb.trans h)) (fun y => (ratio_mem ha hb y).1.le) (ratio_rises ha hb h)

/-- The part of the numbers of the window that is in `[e, m]`: the page's `v`. -/
lemma early_one (hem : e ≤ m) (hmd : m < d) : early e m d (fun _ => 1) = ((m : ℝ) - e + 1) / ((d : ℝ) - e + 1) := by
  unfold early
  simp only [Finset.sum_const, Nat.card_Icc, nsmul_eq_mul, mul_one]
  rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]; push_cast; congr 1 <;> ring

lemma pOf_above (hem : e ≤ m) (hmd : m < d) {x : ℝ × ℝ} (hx : x ∈ Above) : ((m : ℝ) - e + 1) / ((d : ℝ) - e + 1) < pOf e m d x := by
  rw [← early_one hem hmd]
  exact early_falls hem hmd (b := fun _ => 1) (betaLaw_law hx.1 hx.2).pos (fun _ => one_pos) (law_step hx.1 hx.2) (fun _ => (one_mul _).symm) (fun y => (ratio_mem hx.1 hx.2 y).1.le) fun y => (ratio_mem hx.1 hx.2 y).2

/-- The row `[e, m]`. -/
def firstRow (e m d : ℕ) : Row := ⟨e, m, e, d, 1⟩

lemma firstRow_legal (hem : e ≤ m) (hmd : m < d) : (firstRow e m d).Legal :=
  ⟨one_pos, le_rfl, by simp only [firstRow]; exact_mod_cast hem, by simp only [firstRow]; exact_mod_cast hmd.le, Or.inr (by simp only [firstRow]; exact_mod_cast hmd)⟩

lemma pOf_eq (x : ℝ × ℝ) : pOf e m d x = (firstRow e m d).share (betaLaw x.1 x.2) := by
  unfold pOf early firstRow Row.share; rw [chance_coe, chance_coe]

lemma pOf_mem (hem : e ≤ m) (hmd : m < d) {x : ℝ × ℝ} (hx : x ∈ Above) : 0 < pOf e m d x ∧ pOf e m d x < 1 := by
  rw [pOf_eq]
  exact ⟨(betaLaw_law hx.1 hx.2).share_pos (firstRow_legal hem hmd), share_lt_one (betaLaw_law hx.1 hx.2) (firstRow_legal hem hmd)⟩

lemma pOf_continuous (hem : e ≤ m) (hmd : m < d) : ContinuousOn (pOf e m d) Above := fun x hx => by
  have := share_to_member (l := 𝓝[Above] x) (A := Prod.fst) (B := Prod.snd) (continuous_fst.continuousWithinAt.tendsto) (continuous_snd.continuousWithinAt.tendsto) hx.1 hx.2 (firstRow_legal hem hmd) (eventually_mem_nhdsWithin.mono fun _ h => h)
  unfold ContinuousWithinAt; simp only [pOf_eq]; exact this

/-! ## The likelihood of two kinds of rows -/

/-- `p^a (1 - p)^b` is lower at `p` than at `q` if `q` lies between `p` and the peak `a / (a + b)`, or at the peak. -/
lemma two_kinds {a b p q : ℝ} (ha : 0 < a) (hb : 0 < b) (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (hne : p ≠ q) (h : (p - q) * (a - (a + b) * q) ≤ 0) : p ^ a * (1 - p) ^ b < q ^ a * (1 - q) ^ b := by
  have p1 : 0 < 1 - p := by linarith [hp.2]
  have q1 : 0 < 1 - q := by linarith [hq.2]
  have l1 : log (p / q) < p / q - 1 := log_lt_sub_one_of_pos (div_pos hp.1 hq.1) fun h => hne ((div_eq_one_iff_eq hq.1.ne').mp h)
  have l2 : log ((1 - p) / (1 - q)) ≤ (1 - p) / (1 - q) - 1 := log_le_sub_one_of_pos (div_pos p1 q1)
  rw [log_div hp.1.ne' hq.1.ne'] at l1
  rw [log_div p1.ne' q1.ne'] at l2
  have s : a * (p / q - 1) + b * ((1 - p) / (1 - q) - 1) = (p - q) * (a - (a + b) * q) / (q * (1 - q)) := by have := hq.1; field_simp; ring
  have s' := div_nonpos_of_nonpos_of_nonneg h (mul_pos hq.1 q1).le
  rw [rpow_def_of_pos hp.1, rpow_def_of_pos p1, rpow_def_of_pos hq.1, rpow_def_of_pos q1, ← exp_add, ← exp_add, exp_lt_exp]
  nlinarith [mul_lt_mul_of_pos_left l1 ha, mul_le_mul_of_nonneg_left l2 hb.le]

variable {rows : List Row}

/-- Every row has the window `[e, d]` and is `[e, m]` or `[m + 1, d]`. -/
def Once (e m d : ℕ) (rows : List Row) : Prop := ∀ r ∈ rows, r.e = e ∧ r.d = d ∧ (r.s = e ∧ r.b = m ∨ r.s = m + 1 ∧ r.b = d)

/-- The weight of the rows `[e, m]`. -/
noncomputable def firstWeight (e : ℕ) (rows : List Row) : ℝ := (rows.map fun r => if r.s = e then r.n else 0).sum

/-- The weight of all rows. -/
noncomputable def allWeight (rows : List Row) : ℝ := (rows.map Row.n).sum

lemma once_lik (hem : e ≤ m) (hmd : m < d) (h : Once e m d rows) {x : ℝ × ℝ} (hx : x ∈ Above) : lik rows (betaLaw x.1 x.2) = pOf e m d x ^ firstWeight e rows * (1 - pOf e m d x) ^ (allWeight rows - firstWeight e rows) := by
  obtain ⟨p0, p1⟩ := pOf_mem hem hmd hx
  have q0 : 0 < 1 - pOf e m d x := by linarith
  have L := betaLaw_law hx.1 hx.2
  induction rows with
  | nil => simp [lik, firstWeight, allWeight]
  | cons r rows ih =>
    have ih := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
    have c1 : lik (r :: rows) (betaLaw x.1 x.2) = r.share (betaLaw x.1 x.2) ^ r.n * lik rows (betaLaw x.1 x.2) := by simp [lik]
    have c2 : firstWeight e (r :: rows) = (if r.s = e then r.n else 0) + firstWeight e rows := by simp [firstWeight]
    have c3 : allWeight (r :: rows) = r.n + allWeight rows := by simp [allWeight]
    rw [c1, ih, c2, c3]
    obtain ⟨he, hd, ⟨hs, hb⟩ | ⟨hs, hb⟩⟩ := h r List.mem_cons_self
    · have : r.share (betaLaw x.1 x.2) = pOf e m d x := by rw [pOf_eq]; unfold Row.share firstRow; rw [he, hd, hs, hb]
      rw [this, ite_eq_left hs, rpow_add p0, show r.n + allWeight rows - (r.n + firstWeight e rows) = allWeight rows - firstWeight e rows by ring]; ring
    · have : r.share (betaLaw x.1 x.2) = 1 - pOf e m d x := by
        unfold pOf early Row.share; rw [he, hd, hs, hb, chance_coe, chance_coe, sum_split hem hmd]
        have : 0 < ∑ y ∈ Finset.Icc e m, betaLaw x.1 x.2 y + ∑ y ∈ Finset.Icc (m + 1) d, betaLaw x.1 x.2 y :=
          add_pos (Finset.sum_pos (fun y _ => L.pos y) ⟨e, Finset.left_mem_Icc.mpr hem⟩) (Finset.sum_pos (fun y _ => L.pos y) ⟨d, Finset.mem_Icc.mpr ⟨hmd, le_rfl⟩⟩)
        rw [eq_sub_iff_add_eq, ← add_div, add_comm, div_self this.ne']
      rw [this, ite_eq_right (by omega), zero_add, show r.n + allWeight rows - firstWeight e rows = r.n + (allWeight rows - firstWeight e rows) by ring, rpow_add q0]; ring

lemma once_weights (hem : e ≤ m) (hr : ∀ r ∈ rows, r.Legal) (h1 : ∃ r ∈ rows, r.s = e) (h2 : ∃ r ∈ rows, r.s = m + 1) : 0 < firstWeight e rows ∧ 0 < allWeight rows - firstWeight e rows := by
  have d : allWeight rows - firstWeight e rows = (rows.map fun r => if r.s = e then 0 else r.n).sum := by
    unfold allWeight firstWeight
    clear h1 h2 hr
    induction rows with
    | nil => simp
    | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; split_ifs <;> ring
  have pos : ∀ F : Row → ℝ, (∀ r ∈ rows, 0 ≤ F r) → (∃ r ∈ rows, 0 < F r) → 0 < (rows.map F).sum := fun F h0 ⟨r, m, h⟩ =>
    h.trans_le (List.single_le_sum (fun y hy => by obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy; exact h0 s hs) _ (List.mem_map.mpr ⟨r, m, rfl⟩))
  rw [d]
  refine ⟨pos _ (fun r m => ?_) ?_, pos _ (fun r m => ?_) ?_⟩
  · split_ifs <;> [exact (hr r m).weight.le; exact le_rfl]
  · obtain ⟨r, m, h⟩ := h1; exact ⟨r, m, by rw [ite_eq_left h]; exact (hr r m).weight⟩
  · split_ifs <;> [exact le_rfl; exact (hr r m).weight.le]
  · obtain ⟨r, m, h⟩ := h2; exact ⟨r, m, by rw [ite_eq_right (by omega)]; exact (hr r m).weight⟩

/-- **Theorem 26a** of counts.rst. All rows have the same window `[e, d]` and say `[e, m]` or `[m + 1, d]`, both among them. Let `φ` be the share of the weight in the first and `v = (m - e + 1) / (d - e + 1)`. If `φ > v` the highest value is reached on a whole curve of members: from some `α` on at exactly one `β = g α`, with `g` continuous. If `φ ≤ v` no member is best. -/
theorem betaGeo_looked_once (hem : e ≤ m) (hmd : m < d) (hr : ∀ r ∈ rows, r.Legal) (h : Once e m d rows) (h1 : ∃ r ∈ rows, r.s = e) (h2 : ∃ r ∈ rows, r.s = m + 1) :
    (((m : ℝ) - e + 1) / ((d : ℝ) - e + 1) < firstWeight e rows / allWeight rows →
      ∃ (a0 : ℝ) (g : ℝ → ℝ), 0 < a0 ∧ ContinuousOn g (Ioi a0) ∧ ∀ α > a0, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above (α, g α) ∧
        ∀ β, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above (α, β) → β = g α) ∧
    (firstWeight e rows / allWeight rows ≤ ((m : ℝ) - e + 1) / ((d : ℝ) - e + 1) → ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x) := by
  obtain ⟨w1, w2⟩ := once_weights hem hr h1 h2
  set W := firstWeight e rows
  set N := allWeight rows
  have N0 : 0 < N := by linarith
  set φ := W / N with hφ
  have φ0 : 0 < φ := div_pos w1 N0
  have φ1 : φ < 1 := by rw [hφ, div_lt_one N0]; linarith
  have Wφ : W = N * φ := by rw [hφ]; field_simp
  have low : ∀ {p q : ℝ}, 0 < p ∧ p < 1 → 0 < q ∧ q < 1 → p ≠ q → (p - q) * (φ - q) ≤ 0 → p ^ W * (1 - p) ^ (N - W) < q ^ W * (1 - q) ^ (N - W) := fun {p q} hp hq hne h => by
    refine two_kinds w1 w2 hp hq hne ?_
    rw [show W - (W + (N - W)) * q = N * (φ - q) by rw [Wφ]; ring, mul_left_comm]
    exact mul_nonpos_of_nonneg_of_nonpos N0.le h
  have at_peak : ∀ {x : ℝ × ℝ}, x ∈ Above → pOf e m d x = φ → Highest (fun x : ℝ × ℝ => lik rows (betaLaw x.1 x.2)) Above x := fun {x} hx hp => ⟨hx, fun y hy => by
    simp only; rw [once_lik hem hmd h hx, once_lik hem hmd h hy, hp]
    rcases eq_or_ne (pOf e m d y) φ with h | h
    · rw [h]
    · exact (low (pOf_mem hem hmd hy) ⟨φ0, φ1⟩ h (by rw [sub_self, mul_zero])).le⟩
  constructor
  · intro hv
    -- from some `α` on the chance at `β = 1` is above `φ`
    have far1 : Tendsto (fun a : ℝ => pOf e m d (a, 1)) atTop (𝓝 1) := by
      have := share_to_geo (l := (atTop : Filter ℝ)) (A := id) (B := fun _ => 1) (q := 0) (tendsto_atTop_add_const_right _ _ tendsto_id) (tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ _ tendsto_id)) le_rfl (firstRow_legal hem hmd) ((eventually_gt_atTop 0).mono fun a ha => ⟨ha, one_pos⟩)
      have e1 : geoShare 0 (firstRow e m d) = 1 := by
        have one : ∀ b : ℕ, e ≤ b → ∑ y ∈ Finset.Icc e b, (0 : ℝ) ^ (y - e) = 1 := fun b hb => by
          rw [Finset.sum_eq_single_of_mem e (Finset.left_mem_Icc.mpr hb) fun y hy hne => zero_pow (by have := (Finset.mem_Icc.mp hy).1; omega), Nat.sub_self, pow_zero]
        unfold geoShare pathShare firstRow
        simp only [ENat.natCast_ne_top, ite_false, ENat.toNat_natCast]
        rw [one _ hem, one _ (by omega), div_one]
      rw [e1] at this
      simp only [pOf_eq]; exact this
    obtain ⟨a0, ha0⟩ := eventually_atTop.mp (far1.eventually (lt_mem_nhds φ1))
    -- and as `β` grows it goes to `v`
    have ex : ∀ α, max a0 1 < α → ∃ β, 0 < β ∧ pOf e m d (α, β) = φ := fun α hα => by
      have α0 : 0 < α := by linarith [le_max_right a0 1]
      have far2 : Tendsto (fun b : ℝ => pOf e m d (α, b)) atTop (𝓝 (((m : ℝ) - e + 1) / ((d : ℝ) - e + 1))) := by
        have hS : Tendsto (fun b : ℝ => α + b) atTop atTop := tendsto_atTop_add_const_left _ _ tendsto_id
        have hq : Tendsto (fun b : ℝ => b / (α + b)) atTop (𝓝 1) := by
          have := (tendsto_const_nhds (x := α)).div_atTop hS |>.const_sub 1
          rw [sub_zero] at this
          refine this.congr' ((eventually_gt_atTop 0).mono fun b hb => ?_)
          have : 0 < α + b := by positivity
          field_simp; ring
        have := share_to_geo (l := (atTop : Filter ℝ)) (A := fun _ => α) (B := id) (q := 1) hS hq zero_le_one (firstRow_legal hem hmd) ((eventually_gt_atTop 0).mono fun a ha => ⟨α0, ha⟩)
        have e1 : geoShare 1 (firstRow e m d) = ((m : ℝ) - e + 1) / ((d : ℝ) - e + 1) := by
          rw [← early_one hem hmd]
          unfold geoShare pathShare firstRow early
          simp only [ENat.natCast_ne_top, ite_false, ENat.toNat_natCast, one_pow]
        rw [e1] at this
        simp only [pOf_eq]; exact this
      obtain ⟨b, hb, hb1⟩ := ((far2.eventually (gt_mem_nhds hv)).and (eventually_gt_atTop 1)).exists
      have c : ContinuousOn (fun b : ℝ => pOf e m d (α, b)) (Icc 1 b) := (pOf_continuous hem hmd).comp (by fun_prop) fun y hy => ⟨α0, by have := hy.1; simp only; linarith⟩
      obtain ⟨β, hβ, h⟩ := intermediate_value_Icc' hb1.le c ⟨hb.le, (ha0 α (by linarith [le_max_left a0 1])).le⟩
      exact ⟨β, by linarith [hβ.1], h⟩
    have dec : ∀ α, 0 < α → ∀ β β', 0 < β → 0 < β' → pOf e m d (α, β') < pOf e m d (α, β) → β < β' := fun α hα β β' hβ hβ' h => by
      by_contra hn
      rcases (not_lt.mp hn).eq_or_lt with rfl | hn
      · exact lt_irrefl _ h
      · exact lt_asymm h (pOf_anti hem hmd hα hβ' hn)
    choose! g hg using ex
    have amax : 0 < max a0 1 := by have := le_max_right a0 1; linarith
    refine ⟨max a0 1, g, amax, fun α hα => ?_, fun α hα => ⟨at_peak ⟨amax.trans hα, (hg α hα).1⟩ (hg α hα).2, fun β hβ => ?_⟩⟩
    · -- `g` is continuous, as `p` falls in `β`
      have hα : max a0 1 < α := hα
      have α0 := amax.trans hα
      have near : ∀ b, 0 < b → ContinuousAt (fun a => pOf e m d (a, b)) α := fun b hb =>
        ContinuousAt.comp (f := fun a : ℝ => (a, b)) (g := pOf e m d) ((pOf_continuous hem hmd).continuousAt ((isOpen_Ioi.prod isOpen_Ioi).mem_nhds (show (α, b) ∈ Ioi 0 ×ˢ Ioi 0 from ⟨α0, hb⟩))) (by fun_prop)
      refine ContinuousAt.continuousWithinAt (tendsto_order.mpr ⟨fun b hb => ?_, fun b hb => ?_⟩)
      · rcases le_or_gt b 0 with hb0 | hb0
        · filter_upwards [Ioi_mem_nhds hα] with a ha using hb0.trans_lt (hg a ha).1
        · have : φ < pOf e m d (α, b) := by rw [← (hg α hα).2]; exact pOf_anti hem hmd α0 hb0 hb
          filter_upwards [Ioi_mem_nhds hα, (near b hb0).eventually (lt_mem_nhds this)] with a ha h
          exact dec a (amax.trans ha) _ _ hb0 (hg a ha).1 (by rw [(hg a ha).2]; exact h)
      · have hb0 := (hg α hα).1.trans hb
        have : pOf e m d (α, b) < φ := by rw [← (hg α hα).2]; exact pOf_anti hem hmd α0 (hg α hα).1 hb
        filter_upwards [Ioi_mem_nhds hα, (near b hb0).eventually (gt_mem_nhds this)] with a ha h
        exact dec a (amax.trans ha) _ _ (hg a ha).1 hb0 (by rw [(hg a ha).2]; exact h)
    · -- no other `β` is best
      have G := (hg α hα)
      have mem : (α, g α) ∈ Above := ⟨amax.trans hα, G.1⟩
      have p : pOf e m d (α, β) = φ := by
        by_contra hne
        have := hβ.2 _ mem
        simp only at this
        rw [once_lik hem hmd h mem, once_lik hem hmd h hβ.1, G.2] at this
        exact absurd this (not_le.mpr (low (pOf_mem hem hmd hβ.1) ⟨φ0, φ1⟩ hne (by rw [sub_self, mul_zero])))
      by_contra hne
      rcases lt_or_gt_of_ne hne with h | h
      · have := pOf_anti hem hmd mem.1 hβ.1.2 h; rw [p, G.2] at this; exact lt_irrefl _ this
      · have := pOf_anti hem hmd mem.1 G.1 h; rw [p, G.2] at this; exact lt_irrefl _ this
  · rintro hv ⟨x, hx, hm⟩
    -- one with a larger `β` is more likely
    have mem : (x.1, x.2 + 1) ∈ Above := ⟨hx.1, by have := hx.2; simp only; linarith⟩
    have f : pOf e m d (x.1, x.2 + 1) < pOf e m d x := pOf_anti hem hmd hx.1 hx.2 (by linarith)
    have := hm _ mem
    simp only at this
    rw [once_lik hem hmd h mem, once_lik hem hmd h hx] at this
    refine absurd this (not_le.mpr (low (pOf_mem hem hmd hx) (pOf_mem hem hmd mem) f.ne' (mul_nonpos_of_nonneg_of_nonpos (by linarith) ?_)))
    linarith [pOf_above hem hmd mem]

end Surpyval.CountsWindowBetaOnce

#print axioms Surpyval.CountsWindowBetaOnce.betaGeo_looked_once
