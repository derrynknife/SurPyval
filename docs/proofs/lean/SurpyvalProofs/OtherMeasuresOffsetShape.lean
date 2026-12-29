import SurpyvalProofs.OtherMeasuresOffsetCurve
import SurpyvalProofs.OtherMeasuresOffsetRate
import SurpyvalProofs.OtherMeasuresOffsetNone

/-!
# Spacings: when there is a best Weibull, LogNormal or LogLogistic with an offset

`docs/proofs/other_measures.rst`, Theorem 12. A member is `(a, b, s)` with `z = a + b y_s(x - m)`, `s = 1 / (m - γ)`; for `s = 0` it is a *limit law*, a Gumbel, a Normal or a Logistic. Here the bounds on the members whose measure is not low (`in_a_box`),
and what follows from them. The page takes a sequence of members; here each constant is worked out.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetShape

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.DirectSpacingsRows Surpyval.FirstPageFamilies Surpyval.OtherMeasuresSpacings
open Surpyval.OtherMeasuresOffsetCurve
open Surpyval.OtherMeasuresOffsetRate (FirstKnown log_beaten)

variable (K : Law) (m : ℝ)

/-- The place of an age. -/
noncomputable def place (q : ℝ × ℝ × ℝ) (x : ℝ) : ℝ := q.1 + q.2.1 * bentAge q.2.2 (x - m)

/-- How far the age is from the offset, times `s`; 1 for a limit law. -/
def room (q : ℝ × ℝ × ℝ) (x : ℝ) : ℝ := 1 + q.2.2 * (x - m)

/-- The chance to have failed, and the density: both 0 up to the offset. -/
noncomputable def cdf (q : ℝ × ℝ × ℝ) (x : ℝ) : ℝ := if 0 < room m q x then K.F (place m q x) else 0
noncomputable def pdf (q : ℝ × ℝ × ℝ) (x : ℝ) : ℝ := if 0 < room m q x then K.phi (place m q x) * (q.2.1 / room m q x) else 0

/-- The members and the limit laws, with the offset before `t₀`. -/
def Laws (t₀ : ℝ) : Set (ℝ × ℝ × ℝ) := {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ 0 < room m q t₀}

/-- What a unit adds. -/
noncomputable def value (k : Seen) (q : ℝ × ℝ × ℝ) : ℝ := log (LS.seenChance (cdf K m q) (pdf K m q) k)

/-- The log of the product of spacings. -/
noncomputable def height (d : Data) (q : ℝ × ℝ × ℝ) : ℝ := d.measure (cdf K m q) (pdf K m q)

variable {K m} {d : Data} {t₀ : ℝ} {q : ℝ × ℝ × ℝ}

lemma height_rows (q : ℝ × ℝ × ℝ) : height K m d q = ((madeUp d).map fun u => u.n * value K m u.seen q).sum := spacings_are_rows d _ _

lemma room_mono (hq : q ∈ Laws m t₀) {x y : ℝ} (h : x ≤ y) : room m q x ≤ room m q y := by
  unfold room; have := mul_le_mul_of_nonneg_left (sub_le_sub_right h m) hq.2.1; linarith

lemma room_pos (hq : q ∈ Laws m t₀) {x : ℝ} (h : t₀ ≤ x) : 0 < room m q x := hq.2.2.trans_le (room_mono hq h)

/-- The way between two places. -/
lemma place_way (hq : q ∈ Laws m t₀) {x y : ℝ} (hx : t₀ ≤ x) (h : x < y) :
    q.2.1 * (y - x) / room m q y ≤ place m q y - place m q x ∧ place m q y - place m q x ≤ q.2.1 * (y - x) / room m q x := by
  have r := room_pos hq hx
  have k := bentAge_way hq.2.1 (show 0 < 1 + q.2.2 * (x - m) from r) (sub_lt_sub_right h m)
  have e : place m q y - place m q x = q.2.1 * (bentAge q.2.2 (y - m) - bentAge q.2.2 (x - m)) := by unfold place; ring
  rw [e, mul_div_assoc, mul_div_assoc, show y - x = y - m - (x - m) by ring]
  exact ⟨mul_le_mul_of_nonneg_left k.1 hq.1.le, mul_le_mul_of_nonneg_left k.2 hq.1.le⟩

lemma place_lt (hq : q ∈ Laws m t₀) {x y : ℝ} (hx : t₀ ≤ x) (h : x < y) : place m q x < place m q y := by
  have := (place_way hq hx h).1
  have := div_pos (mul_pos hq.1 (sub_pos.2 h)) (room_pos hq (hx.trans h.le))
  linarith

lemma cdf_eq (hq : q ∈ Laws m t₀) {x : ℝ} (hx : t₀ ≤ x) : cdf K m q x = K.F (place m q x) := by simp [cdf, room_pos hq hx]
lemma pdf_eq (hq : q ∈ Laws m t₀) {x : ℝ} (hx : t₀ ≤ x) : pdf K m q x = K.phi (place m q x) * (q.2.1 / room m q x) := by simp [pdf, room_pos hq hx]

lemma cdf_range (q : ℝ × ℝ × ℝ) (x : ℝ) : 0 ≤ cdf K m q x ∧ cdf K m q x < 1 := by
  unfold cdf; split_ifs
  · exact ⟨(K.F_pos _).le, K.F_lt_one _⟩
  · exact ⟨le_rfl, one_pos⟩

/-! ## No row is high -/

/-- The case of Theorem 11 does not hold: there is no tie at `t₀`. -/
def Clear (d : Data) (t₀ : ℝ) : Prop := d.n 0 = 1 ∨ t₀ < d.x 0

/-- The whole way from `t₀` to the last failure. -/
noncomputable def whole (d : Data) (t₀ : ℝ) (m : ℝ) (q : ℝ × ℝ × ℝ) : ℝ := place m q (d.x (Fin.last d.k)) - place m q t₀

/-- A row adds no more than the log of the whole way, times a number of the data, or 0. -/
lemma value_most (ht : FirstKnown d t₀) (hc : Clear d t₀) : ∃ κ, 0 < κ ∧ ∀ q ∈ Laws m t₀, ∀ u ∈ madeUp d, value K m u.seen q ≤ max 0 (log (κ * whole d t₀ m q)) := by
  obtain ⟨M, -, hM⟩ := exists_top K
  have phi : ∀ w, K.phi w ≤ exp M := fun w => exp_le_exp.2 (hM w)
  have lo : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have hi : ∀ j, d.x j ≤ d.x (Fin.last d.k) := fun j => d.ordered.monotone (Fin.le_last j)
  -- before each tie there is an age
  have prev : ∀ j, 2 ≤ d.n j → ∃ t, t₀ ≤ t ∧ t < d.x j := fun j hj => by
    rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨i, rfl⟩
    · rcases hc with h | h
      · omega
      · exact ⟨t₀, le_rfl, h⟩
    · exact ⟨d.x i.castSucc, lo _, d.ordered Fin.castSucc_lt_succ⟩
  have gap : ∃ h > 0, ∀ j, 2 ≤ d.n j → ∃ t, t₀ ≤ t ∧ t < d.x j ∧ h ≤ d.x j - t := by
    classical
    let t : Fin (d.k + 1) → ℝ := fun j => if hj : 2 ≤ d.n j then (prev j hj).choose else d.x j - 1
    have pos : ∀ j, 0 < d.x j - t j := fun j => by
      simp only [t]; split_ifs with hj
      · linarith [(prev j hj).choose_spec.2]
      · linarith
    obtain ⟨i, h⟩ := Finite.exists_min fun j => d.x j - t j
    refine ⟨_, pos i, fun j hj => ⟨t j, ?_, by linarith [pos j], h j⟩⟩
    simp only [t, hj, dite_true]; exact (prev j hj).choose_spec.1
  obtain ⟨h, h0, gap⟩ := gap
  refine ⟨exp M / h, by positivity, fun q hq u hu => ?_⟩
  have c1 := fun x => cdf_range (K := K) (m := m) q x
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, hn⟩ | ⟨c, rfl⟩
  · refine le_max_of_le_left (log_nonpos (c1 _).1 (c1 _).2.le)
  · refine le_max_of_le_left (log_nonpos (sub_pos.2 (c1 _).2).le ?_)
    show 1 - cdf K m q _ ≤ 1; linarith [(c1 (d.x (Fin.last d.k))).1]
  · refine le_max_of_le_left (log_nonpos ?_ ?_)
    · show 0 ≤ cdf K m q _ - cdf K m q _
      rw [cdf_eq hq (lo _), cdf_eq hq (lo _)]; exact sub_nonneg.2 (K.F_strictMono (place_lt hq (lo _) (d.ordered Fin.castSucc_lt_succ))).le
    · show cdf K m q _ - cdf K m q _ ≤ 1; linarith [(c1 (d.x j.succ)).2, (c1 (d.x j.castSucc)).1]
  · -- a tie
    have hj : 2 ≤ d.n j := by
      have : (1:ℝ) < d.n j := by simp only [tied] at hn; linarith
      exact_mod_cast this
    obtain ⟨t, t1, t2, t3⟩ := gap j hj
    refine le_max_of_le_right ?_
    show log (pdf K m q (d.x j)) ≤ _
    rw [pdf_eq hq (lo j)]
    have r := room_pos hq (lo j)
    have bb := div_pos hq.1 r
    refine log_le_log (mul_pos (exp_pos _) bb) ?_
    have w1 := (place_way hq t1 t2).1
    have w2 : place m q (d.x j) - place m q t ≤ whole d t₀ m q := by
      have a : place m q t₀ ≤ place m q t := by rcases t1.eq_or_lt with e | e <;> [rw [e]; exact (place_lt hq le_rfl e).le]
      have b : place m q (d.x j) ≤ place m q (d.x (Fin.last d.k)) := by rcases (hi j).eq_or_lt with e | e <;> [rw [e]; exact (place_lt hq (lo j) e).le]
      unfold whole; linarith
    have w3 : q.2.1 / room m q (d.x j) * h ≤ whole d t₀ m q := by
      calc q.2.1 / room m q (d.x j) * h ≤ q.2.1 / room m q (d.x j) * (d.x j - t) := mul_le_mul_of_nonneg_left t3 bb.le
        _ = q.2.1 * (d.x j - t) / room m q (d.x j) := by ring
        _ ≤ _ := w1.trans w2
    calc K.phi (place m q (d.x j)) * (q.2.1 / room m q (d.x j)) ≤ exp M * (whole d t₀ m q / h) := mul_le_mul (phi _) ((le_div_iff₀ h0).2 w3) bb.le (exp_pos _).le
      _ = _ := by ring
  · refine le_max_of_le_left ?_
    simp only [censored]
    split_ifs with hr
    · refine log_nonpos (sub_pos.2 (c1 _).2).le ?_
      show 1 - cdf K m q _ ≤ 1; linarith [(c1 (d.age c)).1]
    · exact log_nonpos (c1 _).1 (c1 _).2.le

/-- So where the sum is not low, no single row is. -/
lemma one_row {v : Units → ℝ} {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n) {M : ℝ} (hM : 0 ≤ M) (hv : ∀ u ∈ rows, v u ≤ M) {u : Units} (hu : u ∈ rows) :
    (rows.map fun u => u.n * v u).sum - (rows.map fun u => u.n).sum * M ≤ u.n * v u := by
  have nn : ∀ k : List Units, (∀ u ∈ k, u ∈ rows) → (k.map fun u => u.n * v u).sum ≤ (k.map fun u => u.n).sum * M := fun k hk => by
    rw [← List.sum_map_mul_right]
    exact List.sum_le_sum fun w hw => mul_le_mul_of_nonneg_left (hv w (hk w hw)) (h w (hk w hw)).le
  obtain ⟨a, b, rfl⟩ := List.append_of_mem hu
  have ha := nn a fun w hw => by simp [hw]
  have hb := nn b fun w hw => by simp [hw]
  have hn := mul_nonneg (h u hu).le hM
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons]
  nlinarith

lemma made_pos : ∀ u ∈ madeUp d, 0 < u.n := by
  intro u hu
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, h0⟩ | ⟨c, rfl⟩
  · exact one_pos
  · exact one_pos
  · exact one_pos
  · exact h0
  · exact d.some_seen c

/-! ## The box -/

/-- Steps (i) and (ii) of the page: where the measure is not low, all places are between two numbers, and those of two neighbouring failures are at least some way apart. -/
lemma places_held (ht : FirstKnown d t₀) (hc : Clear d t₀) (M : ℝ) :
    ∃ Z δ, 0 < Z ∧ 0 < δ ∧ ∀ q ∈ Laws m t₀, M ≤ height K m d q → -Z ≤ place m q t₀ ∧ place m q (d.x (Fin.last d.k)) ≤ Z ∧ ∀ j : Fin d.k, δ ≤ place m q (d.x j.succ) - place m q (d.x j.castSucc) := by
  obtain ⟨κ, k0, most⟩ := value_most (K := K) (m := m) ht hc
  obtain ⟨C1, k1, hk1, hF⟩ := log_F_le K
  obtain ⟨C2, k2, hk2, hS⟩ := log_S_le K
  obtain ⟨M', -, hM'⟩ := exists_top K
  have phi : ∀ w, K.phi w ≤ exp M' := fun w => exp_le_exp.2 (hM' w)
  have lo : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  set T := ((madeUp d).map fun u => u.n).sum
  have T0 : 0 ≤ T := List.sum_nonneg fun a ha => by obtain ⟨u, hu, rfl⟩ := List.mem_map.1 ha; exact (made_pos u hu).le
  -- the unit known to have failed by `t₀`
  obtain ⟨u₁, m1, s1⟩ : ∃ u ∈ madeUp d, u.seen = .failedBy t₀ := by
    rcases ht.is with e | ⟨c, hc, e⟩
    · rw [e]; exact ⟨_, (mem_madeUp d).2 (Or.inl rfl), rfl⟩
    · exact ⟨censored d c, (mem_madeUp d).2 (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, rfl⟩)))), by simp [censored, hc, e]⟩
  have m2 : (⟨.running (d.x (Fin.last d.k)), 1⟩ : Units) ∈ madeUp d := (mem_madeUp d).2 (Or.inr (Or.inl rfl))
  have n1 := made_pos u₁ m1
  have row : ∀ q ∈ Laws m t₀, M ≤ height K m d q → ∀ u ∈ madeUp d, M - T * max 0 (log (κ * whole d t₀ m q)) ≤ u.n * value K m u.seen q := fun q hq hM u hu => by
    have := one_row (v := fun u => value K m u.seen q) made_pos (le_max_left _ _) (most q hq) hu
    rw [← height_rows] at this; linarith
  have first : ∀ q ∈ Laws m t₀, value K m u₁.seen q ≤ C1 + k1 * place m q t₀ := fun q hq => by
    rw [s1]; show log (cdf K m q t₀) ≤ _; rw [cdf_eq hq le_rfl]; exact hF _
  have last : ∀ q ∈ Laws m t₀, value K m (.running (d.x (Fin.last d.k))) q ≤ C2 - k2 * place m q (d.x (Fin.last d.k)) := fun q hq => by
    show log (1 - cdf K m q _) ≤ _
    rw [cdf_eq hq (lo _), show 1 - K.F (place m q (d.x (Fin.last d.k))) = K.S (place m q (d.x (Fin.last d.k))) by linarith [K.F_add_S (place m q (d.x (Fin.last d.k)))]]; exact hS _
  -- the whole way is held
  set c := min k2 (u₁.n * k1) / 2
  have c0 : 0 < c := half_pos (lt_min hk2 (mul_pos n1 hk1))
  obtain ⟨C, hC⟩ := log_beaten T0 (show 0 < c / (2 * κ) by positivity)
  set R := 2 * (max C2 (u₁.n * C1) - M + C) / c with hR
  have wh : ∀ q ∈ Laws m t₀, M ≤ height K m d q → whole d t₀ m q ≤ max R 1 := fun q hq hM => by
    by_contra h
    rw [not_le, max_lt_iff] at h
    obtain ⟨h1, h2⟩ := h
    have w0 : 0 < whole d t₀ m q := by linarith
    have l := hC _ (mul_pos k0 w0)
    rw [show c / (2 * κ) * (κ * whole d t₀ m q) = c / 2 * whole d t₀ m q by field_simp] at l
    have a := row q hq hM u₁ m1
    have b := row q hq hM _ m2
    simp only [one_mul] at b
    have a' := mul_le_mul_of_nonneg_left (first q hq) n1.le
    have b' := last q hq
    have key : c * whole d t₀ m q ≤ max C2 (u₁.n * C1) - M + T * max 0 (log (κ * whole d t₀ m q)) := by
      have c1 : 2 * c ≤ k2 := by simp only [c]; linarith [min_le_left k2 (u₁.n * k1)]
      have c2 : 2 * c ≤ u₁.n * k1 := by simp only [c]; linarith [min_le_right k2 (u₁.n * k1)]
      rcases le_total (whole d t₀ m q / 2) (place m q (d.x (Fin.last d.k))) with g | g
      · have e1 := mul_le_mul_of_nonneg_left g hk2.le
        have e2 := mul_le_mul_of_nonneg_right c1 w0.le
        have := le_max_left C2 (u₁.n * C1); linarith
      · have g' : place m q t₀ ≤ -(whole d t₀ m q / 2) := by unfold whole at g ⊢; linarith
        have e1 := mul_le_mul_of_nonneg_left g' (mul_pos n1 hk1).le
        have e2 := mul_le_mul_of_nonneg_right c2 w0.le
        have := le_max_right C2 (u₁.n * C1); linarith
    rw [hR, div_lt_iff₀ c0] at h1
    linarith
  -- so no row is low
  set U := max 0 (log (κ * max R 1))
  have low : ∀ q ∈ Laws m t₀, M ≤ height K m d q → 0 < whole d t₀ m q → ∀ u ∈ madeUp d, M - T * U ≤ u.n * value K m u.seen q := fun q hq hM w0 u hu => by
    have l : max 0 (log (κ * whole d t₀ m q)) ≤ U := max_le_max le_rfl (log_le_log (mul_pos k0 w0) (mul_le_mul_of_nonneg_left (wh q hq hM) k0.le))
    linarith [row q hq hM u hu, mul_le_mul_of_nonneg_left l T0]
  -- where the whole way is 0 the logs are 0 too
  have low : ∀ q ∈ Laws m t₀, M ≤ height K m d q → ∀ u ∈ madeUp d, M - T * U ≤ u.n * value K m u.seen q := fun q hq hM u hu => by
    have w : 0 ≤ whole d t₀ m q := by
      unfold whole
      rcases (lo (Fin.last d.k)).eq_or_lt with e | e
      · rw [← e, sub_self]
      · exact (sub_pos.2 (place_lt hq le_rfl e)).le
    rcases w.eq_or_lt with e | e
    · have r := row q hq hM u hu
      rw [← e, mul_zero, log_zero, max_self, mul_zero, sub_zero] at r
      have := mul_nonneg T0 (le_max_left 0 (log (κ * max R 1))); linarith
    · exact low q hq hM e u hu
  set G := M - T * U
  refine ⟨max 1 (max ((C2 - G) / k2) ((C1 - G / u₁.n) / k1)), exp G / exp M', lt_max_of_lt_left one_pos, by positivity, fun q hq hM => ⟨?_, ?_, fun j => ?_⟩⟩
  · have a := (low q hq hM u₁ m1).trans (mul_le_mul_of_nonneg_left (first q hq) n1.le)
    have a' : G / u₁.n ≤ C1 + k1 * place m q t₀ := by rw [div_le_iff₀ n1]; linarith
    have : -place m q t₀ ≤ (C1 - G / u₁.n) / k1 := by rw [le_div_iff₀ hk1]; linarith
    linarith [(le_max_right ((C2 - G) / k2) ((C1 - G / u₁.n) / k1)).trans (le_max_right 1 _)]
  · have b := low q hq hM _ m2
    simp only [one_mul] at b
    have : place m q (d.x (Fin.last d.k)) ≤ (C2 - G) / k2 := by rw [le_div_iff₀ hk2]; linarith [last q hq]
    linarith [(le_max_left ((C2 - G) / k2) ((C1 - G / u₁.n) / k1)).trans (le_max_right 1 _)]
  · have g := low q hq hM (OtherMeasuresSpacings.between d j) ((mem_madeUp d).2 (Or.inr (Or.inr (Or.inl ⟨j, rfl⟩))))
    have hlt := place_lt hq (lo j.castSucc) (d.ordered (Fin.castSucc_lt_succ (i := j)))
    have p := sub_pos.2 (K.F_strictMono hlt)
    have e : (OtherMeasuresSpacings.between d j).n * value K m (OtherMeasuresSpacings.between d j).seen q = log (K.F (place m q (d.x j.succ)) - K.F (place m q (d.x j.castSucc))) := by
      show 1 * log (cdf K m q _ - cdf K m q _) = _
      rw [one_mul, cdf_eq hq (lo _), cdf_eq hq (lo _)]
    rw [e] at g
    have g' := (exp_le_exp.2 g).trans_eq (exp_log p)
    obtain ⟨w, -, hw⟩ := exists_hasDerivAt_eq_slope K.F K.phi hlt (fun z _ => (K.hasDerivAt_F z).continuousAt.continuousWithinAt) fun z _ => K.hasDerivAt_F z
    have := phi w
    rw [hw, div_le_iff₀ (sub_pos.2 hlt)] at this
    rw [div_le_iff₀ (exp_pos _)]; linarith

/-- Steps (iii) and (iv): with two failures at different ages after `t₀`, such laws are in a closed and bounded set of laws. -/
lemma in_a_box (ht : FirstKnown d t₀) (hc : Clear d t₀) (hm : t₀ < m) (hi : ∃ i : Fin d.k, t₀ < d.x i.castSucc) (M : ℝ) :
    ∃ B, IsCompact B ∧ B ⊆ Laws m t₀ ∧ ∀ q ∈ Laws m t₀, M ≤ height K m d q → q ∈ B := by
  obtain ⟨i, hi⟩ := hi
  obtain ⟨Z, δ, Z0, δ0, held⟩ := places_held (K := K) (m := m) ht hc M
  set x := d.x i.castSucc
  set y := d.x i.succ
  have hxy : x < y := d.ordered Fin.castSucc_lt_succ
  have w1 : 0 < x - t₀ := sub_pos.2 hi
  have w2 : 0 < y - x := sub_pos.2 hxy
  have w3 : 0 < m - t₀ := sub_pos.2 hm
  set Q := 2 * Z * (y - x) / (δ * (x - t₀))
  have Q0 : 0 < Q := by positivity
  set η := 1 / (1 + exp Q * (m - t₀) / (x - t₀))
  have η0 : 0 < η := by positivity
  set A := 1 + |x - m| / (m - t₀)
  have A0 : 0 < A := by positivity
  set b₀ := δ * η / (y - x)
  have b0 : 0 < b₀ := by positivity
  set b₁ := 2 * Z * A / (x - t₀)
  set a₁ := Z + b₁ * ((m - t₀) / η)
  set s₁ := 1 / (m - t₀)
  refine ⟨(Icc (-a₁) a₁ ×ˢ (Icc b₀ b₁ ×ˢ Icc 0 s₁)) ∩ {q | η ≤ room m q t₀}, ?_, ?_, ?_⟩
  · exact (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)).inter_right (isClosed_le continuous_const (by unfold room; fun_prop))
  · rintro q ⟨⟨-, ⟨h1, -⟩, h2, -⟩, h3⟩
    exact ⟨b0.trans_le h1, h2, η0.trans_le h3⟩
  intro q hq hM
  obtain ⟨z1, z2, gaps⟩ := held q hq hM
  have gi := gaps i
  have rx := room_pos hq hi.le
  have r0 := hq.2.2
  have b := hq.1
  have ylast : place m q y ≤ place m q (d.x (Fin.last d.k)) := by
    rcases (d.ordered.monotone (Fin.le_last i.succ)).eq_or_lt with e | e
    · exact (congrArg _ e).le
    · exact (place_lt hq (hi.le.trans hxy.le) e).le
  have way : place m q x - place m q t₀ ≤ 2 * Z := by linarith [place_lt hq hi.le hxy]
  -- `b / room` between two numbers
  have u1 : q.2.1 * (x - t₀) ≤ 2 * Z * room m q x := by
    have := (place_way hq le_rfl hi).1.trans way
    rwa [div_le_iff₀ rx] at this
  have u2 : δ * room m q x ≤ q.2.1 * (y - x) := by
    have := gi.trans (place_way hq hi.le hxy).2
    rwa [le_div_iff₀ rx] at this
  have rr : room m q x = room m q t₀ + q.2.2 * (x - t₀) := by unfold room; ring
  have r1 : 1 = room m q t₀ + q.2.2 * (m - t₀) := by unfold room; ring
  have ratio : room m q x ≤ exp Q * room m q t₀ := by
    rcases hq.2.1.eq_or_lt with s0 | s0
    · rw [rr, ← s0]; nlinarith [one_le_exp Q0.le]
    · have e := bentAge_ratio (e := x - m) s0 (show 0 < 1 + q.2.2 * (t₀ - m) from r0) rx
      have e' : log (room m q x / room m q t₀) = q.2.2 * (place m q x - place m q t₀) / q.2.1 := by
        show log ((1 + q.2.2 * (x - m)) / (1 + q.2.2 * (t₀ - m))) = _
        rw [← e]; unfold place; field_simp; ring
      have le : log (room m q x / room m q t₀) ≤ Q := by
        rw [e', div_le_iff₀ b]
        have h1 : q.2.2 * (place m q x - place m q t₀) ≤ q.2.2 * (2 * Z) := mul_le_mul_of_nonneg_left way s0.le
        have h2 : q.2.2 * (x - t₀) ≤ room m q x := by linarith
        have h3 : Q * q.2.1 * (x - t₀) = 2 * Z * (q.2.1 * (y - x)) / δ := by simp only [Q]; field_simp
        have h4 : 2 * Z * (q.2.2 * (x - t₀)) ≤ 2 * Z * (q.2.1 * (y - x)) / δ := by
          rw [le_div_iff₀ δ0]
          have := mul_le_mul_of_nonneg_left h2 δ0.le
          have := mul_le_mul_of_nonneg_left (this.trans u2) (by linarith : 0 ≤ 2 * Z)
          linarith
        refine h1.trans (le_of_mul_le_mul_right ?_ w1)
        rw [h3]; linarith
      have := (log_le_iff_le_exp (div_pos rx r0)).1 le
      rwa [div_le_iff₀ r0] at this
  have rη : η ≤ room m q t₀ := by
    have h1 : q.2.2 * (x - t₀) ≤ exp Q * room m q t₀ := by linarith
    have h2 : q.2.2 * (m - t₀) ≤ exp Q * (m - t₀) / (x - t₀) * room m q t₀ := by
      have := mul_le_mul_of_nonneg_right h1 (div_pos w3 w1).le
      calc q.2.2 * (m - t₀) = q.2.2 * (x - t₀) * ((m - t₀) / (x - t₀)) := by field_simp
        _ ≤ _ := this
        _ = _ := by ring
    simp only [η]
    rw [div_le_iff₀ (by positivity)]; linarith
  have sle : q.2.2 ≤ s₁ := by simp only [s₁]; rw [le_div_iff₀ w3]; linarith
  have rA : room m q x ≤ A := by
    have : q.2.2 * (x - m) ≤ s₁ * |x - m| := (mul_le_mul_of_nonneg_left (le_abs_self _) hq.2.1).trans (mul_le_mul_of_nonneg_right sle (abs_nonneg _))
    simp only [A]; unfold room
    calc 1 + q.2.2 * (x - m) ≤ 1 + s₁ * |x - m| := by linarith
      _ = _ := by simp only [s₁]; ring
  have bl : b₀ ≤ q.2.1 := by
    simp only [b₀]; rw [div_le_iff₀ w2]
    have : room m q t₀ ≤ room m q x := room_mono hq hi.le
    exact (mul_le_mul_of_nonneg_left (rη.trans this) δ0.le).trans u2
  have bu : q.2.1 ≤ b₁ := by
    simp only [b₁]; rw [le_div_iff₀ w1]
    exact u1.trans (mul_le_mul_of_nonneg_left rA (by linarith))
  have c1 : -((m - t₀) / η) ≤ bentAge q.2.2 (t₀ - m) ∧ bentAge q.2.2 (t₀ - m) ≤ 0 := by
    have := bentAge_way hq.2.1 (show 0 < 1 + q.2.2 * (t₀ - m) from r0) (sub_neg.2 hm)
    rw [bentAge_at_zero, zero_sub, zero_sub, neg_sub, mul_zero, add_zero, div_one] at this
    have h := div_le_div_of_nonneg_left w3.le η0 rη
    have h' : (m - t₀) / (1 + q.2.2 * (t₀ - m)) ≤ (m - t₀) / η := h
    exact ⟨by linarith, by linarith⟩
  have b1 : 0 ≤ b₁ := b.le.trans bu
  have ab : |q.2.1 * bentAge q.2.2 (t₀ - m)| ≤ b₁ * ((m - t₀) / η) := by
    rw [abs_mul, abs_of_pos b, abs_of_nonpos c1.2]
    exact mul_le_mul bu (by linarith) (by linarith) b1
  have ea : q.1 = place m q t₀ - q.2.1 * bentAge q.2.2 (t₀ - m) := by unfold place; ring
  have zt : place m q t₀ ≤ Z := by linarith [place_lt hq le_rfl hi, place_lt hq hi.le hxy]
  have ha := abs_le.1 ab
  exact ⟨⟨⟨by simp only [a₁]; linarith, by simp only [a₁]; linarith⟩, ⟨bl, bu⟩, hq.2.1, sle⟩, rη⟩

end Surpyval.OtherMeasuresOffsetShape
