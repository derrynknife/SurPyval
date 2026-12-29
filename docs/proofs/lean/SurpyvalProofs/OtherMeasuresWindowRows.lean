import SurpyvalProofs.OtherMeasuresWindow

/-!
# The product of spacings in a window is the likelihood of made-up rows of `y`

For **Theorem 25** of `docs/proofs/other_measures.rst`: `product` of `DirectSpacingsWindow.lean`, the page's product of spacings by the law in the window, for an Exponential or a Rayleigh. `Inside` says that all ages are in the window from `s ≥ 0` to `e`, which may have no end.

* `window_product`: its log is the `value` of the rows `made` and a number that does not hang on the rate.
* `spacings_window_open`, `spacings_window_shut`: Theorem 25 for it.
-/

open Real Set Filter Topology

namespace Surpyval.OtherMeasuresWindowRows

open OtherMeasuresRate OtherMeasuresWindow DirectSpacingsWindow

variable {g : Gauge} {d : Data} {s : ℝ} {e : End}

/-- The end of the window as an extended number. -/
noncomputable def ext : End → EReal
  | ⊤ => ⊤
  | (t : ℝ) => (t : EReal)

/-- The value of `y` at an end. -/
noncomputable def yEnd (g : Gauge) : End → End
  | ⊤ => ⊤
  | (t : ℝ) => (g.y t : End)

/-- The distribution function with its two ends. -/
noncomputable def Fe (g : Gauge) (l : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (x : ℝ) => g.F l x

/-- All ages in the window, the failures inside it. -/
structure Inside (d : Data) (s : ℝ) (e : End) : Prop where
  start : 0 ≤ s
  ordered : StrictMono d.x
  first : s < d.x 0
  last : (d.x (Fin.last d.k) : End) < e
  runs : ∀ c, d.runs c = true → s ≤ d.age c ∧ (d.age c : End) < e
  found : ∀ c, d.runs c = false → s < d.age c ∧ (d.age c : End) ≤ e

/-- The chance between two ages. -/
lemma chance_eq {p : ℝ} {q : End} (hp : 0 ≤ p) (hpq : (p : End) < q) {l : ℝ} (hl : 0 < l) : Fe g l (ext q) - Fe g l (p : EReal) = exp (-(l * g.y p) + endLog (g.y p) (yEnd g q) l) := by
  induction q using WithTop.recTopCoe with
  | top =>
    show 1 - (1 - exp (-(l * g.y p))) = exp (-(l * g.y p) + 0)
    rw [add_zero]; ring
  | coe q =>
    have h := WithTop.coe_lt_coe.1 hpq
    have w : 0 < g.y q - g.y p := sub_pos.2 (g.rises (mem_Ici.2 hp) (mem_Ici.2 (hp.trans h.le)) h)
    have pos : 0 < 1 - exp (-(l * (g.y q - g.y p))) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hl w)))
    show 1 - exp (-(l * g.y q)) - (1 - exp (-(l * g.y p))) = exp (-(l * g.y p) + log (1 - exp (-(l * (g.y q - g.y p)))))
    rw [exp_add, exp_log pos, mul_sub, ← exp_add]; ring_nf

lemma yEnd_lt {p : ℝ} {q : End} (hp : 0 ≤ p) (h : (p : End) < q) : (g.y p : End) < yEnd g q := by
  induction q using WithTop.recTopCoe with
  | top => exact WithTop.coe_lt_top _
  | coe q => have h := WithTop.coe_lt_coe.1 h; exact WithTop.coe_lt_coe.2 (g.rises (mem_Ici.2 hp) (mem_Ici.2 (hp.trans h.le)) h)

lemma yEnd_le {p : ℝ} {q : End} (hp : 0 ≤ p) (h : (p : End) ≤ q) : (g.y p : End) ≤ yEnd g q := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (yEnd_lt hp h).le

/-- The row of a made-up unit. -/
noncomputable def rowOf (g : Gauge) (s : ℝ) (e : End) : Known → WSeen
  | .failedAt x => .at (g.y x)
  | .failedBy x => .range (g.y s) (g.y x : End)
  | .running x => .range (g.y x) (yEnd g e)
  | .failedBetween p q => .range (g.y p) (g.y q : End)

/-- What the density in the age has more than that in `y`. -/
noncomputable def more (g : Gauge) : Known → ℝ
  | .failedAt x => log (g.dy x)
  | _ => 0

/-- What is known of a unit is of ages in the window. -/
def Good (s : ℝ) (e : End) : Known → Prop
  | .failedAt x => s < x ∧ (x : End) < e
  | .failedBy x => s < x ∧ (x : End) ≤ e
  | .running x => s ≤ x ∧ (x : End) < e
  | .failedBetween p q => s < p ∧ p < q ∧ (q : End) < e

lemma known_value (hs : 0 ≤ s) (hse : (s : End) < e) {u : Known} (h : Good s e u) (n : ℝ) {l : ℝ} (hl : 0 < l) :
    0 < u.lik (Fe g l) (g.f l) (s : EReal) (ext e) ∧ log (u.lik (Fe g l) (g.f l) (s : EReal) (ext e)) = rowValue (g.y s) (yEnd g e) ⟨rowOf g s e u, n⟩ l + more g u := by
  have W := chance_eq (g := g) hs hse hl
  cases u with
  | failedAt x =>
    have hx : 0 < x := hs.trans_lt h.1
    have dp := g.slope_pos x hx
    simp only [Known.lik]
    rw [W]
    have fp : 0 < g.f l x := mul_pos (mul_pos hl dp) (exp_pos _)
    refine ⟨div_pos fp (exp_pos _), ?_⟩
    rw [log_div fp.ne' (exp_pos _).ne', log_exp, Gauge.f, log_mul (by positivity) (exp_pos _).ne', log_mul hl.ne' dp.ne', log_exp]
    simp only [rowValue, rowOf, more]; ring
  | failedBy x =>
    have c := chance_eq (g := g) hs (show (s : End) < (x : End) from WithTop.coe_lt_coe.2 h.1) hl
    simp only [Known.lik]
    have c' : Fe g l (x : EReal) - Fe g l (s : EReal) = _ := c
    rw [W, c']
    refine ⟨div_pos (exp_pos _) (exp_pos _), ?_⟩
    rw [log_div (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]
    simp only [rowValue, rowOf, more, yEnd]; ring
  | running x =>
    have c := chance_eq (g := g) (hs.trans h.1) h.2 hl
    simp only [Known.lik]
    rw [W, c]
    refine ⟨div_pos (exp_pos _) (exp_pos _), ?_⟩
    rw [log_div (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]
    simp only [rowValue, rowOf, more]; ring
  | failedBetween p q =>
    have c := chance_eq (g := g) (hs.trans h.1.le) (show (p : End) < (q : End) from WithTop.coe_lt_coe.2 h.2.1) hl
    simp only [Known.lik]
    have c' : Fe g l (q : EReal) - Fe g l (p : EReal) = _ := c
    rw [W, c']
    refine ⟨div_pos (exp_pos _) (exp_pos _), ?_⟩
    rw [log_div (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]
    simp only [rowValue, rowOf, more, yEnd]; ring

lemma row_legal (hs : 0 ≤ s) {u : Known} (h : Good s e u) {n : ℝ} (hn : 0 < n) : (⟨rowOf g s e u, n⟩ : WRow).Legal (g.y s) (yEnd g e) := by
  have mono : ∀ {p q : ℝ}, 0 ≤ p → p ≤ q → g.y p ≤ g.y q := fun hp h => g.rises.monotoneOn (mem_Ici.2 hp) (mem_Ici.2 (hp.trans h)) h
  refine ⟨hn, ?_⟩
  cases u with
  | failedAt x => exact ⟨mono hs h.1.le, yEnd_le (hs.trans h.1.le) h.2.le⟩
  | failedBy x => exact ⟨le_rfl, WithTop.coe_lt_coe.2 (g.rises (mem_Ici.2 hs) (mem_Ici.2 (hs.trans h.1.le)) h.1), yEnd_le (hs.trans h.1.le) h.2⟩
  | running x => exact ⟨mono hs h.1, yEnd_lt (hs.trans h.1) h.2, le_rfl⟩
  | failedBetween p q =>
    have hp := hs.trans h.1.le
    exact ⟨mono hs h.1.le, WithTop.coe_lt_coe.2 (g.rises (mem_Ici.2 hp) (mem_Ici.2 (hp.trans h.2.1.le)) h.2.1), yEnd_le (hp.trans h.2.1.le) h.2.2.le⟩

variable (d) in
/-- All made-up rows are of ages in the window. -/
lemma rows_good (h : Inside d s e) : ∀ i, Good s e (rows d i).1 := by
  have lo : ∀ j, s < d.x j := fun j => h.first.trans_le (h.ordered.monotone (Fin.zero_le j))
  have hi : ∀ j, (d.x j : End) < e := fun j => lt_of_le_of_lt (WithTop.coe_le_coe.2 (h.ordered.monotone (Fin.le_last j))) h.last
  rintro (j | j | (_ | _) | c)
  · exact ⟨lo j, hi j⟩
  · exact ⟨lo _, h.ordered Fin.castSucc_lt_succ, hi _⟩
  · exact ⟨h.first, (hi 0).le⟩
  · exact ⟨(lo _).le, h.last⟩
  · simp only [rows]
    split_ifs with hr
    · exact h.runs c hr
    · exact h.found c (by simpa using hr)

open Classical in
/-- The made-up rows in `y`; those of no unit are left out. -/
noncomputable def made (g : Gauge) (d : Data) (s : ℝ) (e : End) : List WRow :=
  ((Finset.univ.filter fun i => 0 < (rows d i).2).toList.map fun i => ⟨rowOf g s e (rows d i).1, ((rows d i).2 : ℝ)⟩)

lemma mem_made {r : WRow} : r ∈ made g d s e ↔ ∃ i, 0 < (rows d i).2 ∧ (⟨rowOf g s e (rows d i).1, ((rows d i).2 : ℝ)⟩ : WRow) = r := by
  simp [made]

/-- What the densities in the age have more than those in `y`: it does not hang on the rate. -/
noncomputable def constant (g : Gauge) (d : Data) : ℝ := ∑ i, ((rows d i).2 : ℝ) * more g (rows d i).1

lemma start_lt (h : Inside d s e) : (s : End) < e := (WithTop.coe_lt_coe.2 (h.first.trans_le (h.ordered.monotone (Fin.zero_le (Fin.last d.k))))).trans h.last

/-- The log of the product of spacings in the window. -/
theorem window_product (h : Inside d s e) {l : ℝ} (hl : 0 < l) : log (product d (Fe g l) (g.f l) (s : EReal) (ext e)) = value (g.y s) (yEnd g e) (made g d s e) l + constant g d := by
  classical
  have W := chance_eq (g := g) h.start (start_lt h) hl
  have good := rows_good d h
  have key := fun i => known_value (g := g) h.start (start_lt h) (good i) ((rows d i).2 : ℝ) hl
  rw [spacings_window d (Fe g l) (g.f l) _ _ (fun he => by rw [he, sub_self] at W; exact absurd W (exp_pos _).ne) fun i _ => (key i).1]
  have e1 : ∀ i, ((rows d i).2 : ℝ) * log ((rows d i).1.lik (Fe g l) (g.f l) (s : EReal) (ext e)) = ((rows d i).2 : ℝ) * rowValue (g.y s) (yEnd g e) ⟨rowOf g s e (rows d i).1, ((rows d i).2 : ℝ)⟩ l + ((rows d i).2 : ℝ) * more g (rows d i).1 := fun i => by rw [(key i).2]; ring
  rw [Finset.sum_congr rfl fun i _ => e1 i, Finset.sum_add_distrib]
  congr 1
  unfold OtherMeasuresWindow.value made
  rw [List.map_map, Finset.sum_map_toList, Finset.sum_filter]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs with h0
  · rfl
  · have : (rows d i).2 = 0 := by omega
    rw [this]; simp

lemma made_ready (h : Inside d s e) : (∀ r ∈ made g d s e, r.Legal (g.y s) (yEnd g e)) ∧ (∃ r ∈ made g d s e, r.Tells (yEnd g e)) ∧ ∃ r ∈ made g d s e, r.Later (g.y s) := by
  have good := rows_good d h
  have x0 : 0 ≤ d.x 0 := h.start.trans h.first.le
  have xl : s < d.x (Fin.last d.k) := h.first.trans_le (h.ordered.monotone (Fin.zero_le _))
  refine ⟨fun r hr => ?_, ⟨_, mem_made.2 ⟨.inr (.inr (.inl false)), one_pos, rfl⟩, ?_⟩, ⟨_, mem_made.2 ⟨.inr (.inr (.inl true)), one_pos, rfl⟩, ?_⟩⟩
  · obtain ⟨i, h0, rfl⟩ := mem_made.1 hr
    exact row_legal h.start (good i) (by exact_mod_cast h0)
  · exact ⟨WithTop.coe_lt_top _, yEnd_lt x0 (lt_of_le_of_lt (WithTop.coe_le_coe.2 (h.ordered.monotone (Fin.zero_le _))) h.last)⟩
  · exact g.rises (mem_Ici.2 h.start) (mem_Ici.2 (h.start.trans xl.le)) xl

/-- The best rates are those of the rows. -/
lemma highest_iff (h : Inside d s e) (l : ℝ) : Highest (fun l => log (product d (Fe g l) (g.f l) (s : EReal) (ext e))) (Ioi 0) l ↔ Highest (value (g.y s) (yEnd g e) (made g d s e)) (Ioi 0) l := by
  constructor
  · rintro ⟨h0, h1⟩
    refine ⟨h0, fun l' h' => ?_⟩
    have := h1 l' h'
    simp only [window_product h (show 0 < l' from h'), window_product h (show 0 < l from h0)] at this; linarith
  · rintro ⟨h0, h1⟩
    refine ⟨h0, fun l' h' => ?_⟩
    have := h1 l' h'
    simp only [window_product h (show 0 < l' from h'), window_product h (show 0 < l from h0)]; linarith

/-- **Theorem 25** of other_measures.rst, by the product of spacings, in a window without an end: exactly one best rate. -/
theorem spacings_window_open (h : Inside d s ⊤) : ∃! l, Highest (fun l => log (product d (Fe g l) (g.f l) (s : EReal) ⊤)) (Ioi 0) l := by
  obtain ⟨a, b, c⟩ := made_ready (g := g) h
  exact (existsUnique_congr (highest_iff h)).2 (window_one_best a b c)

/-- **Theorem 25** of other_measures.rst, by the product of spacings, in a window from `s` to `t`: exactly one best rate if the mean of the middles of the made-up rows, in `y`, is below the middle of the window, and none otherwise. -/
theorem spacings_window_shut {t : ℝ} (h : Inside d s (t : End)) :
    let rows := made g d s (t : End)
    let mean := (rows.map fun r => r.n * r.middle (g.y t)).sum / (rows.map fun r => r.n).sum
    (mean < (g.y s + g.y t) / 2 → ∃! l, Highest (fun l => log (product d (Fe g l) (g.f l) (s : EReal) (t : EReal))) (Ioi 0) l) ∧
      ((g.y s + g.y t) / 2 ≤ mean → ¬∃ l, Highest (fun l => log (product d (Fe g l) (g.f l) (s : EReal) (t : EReal))) (Ioi 0) l) := by
  intro rows mean
  obtain ⟨a, b, c⟩ := made_ready (g := g) h
  have hst := WithTop.coe_lt_coe.1 (start_lt h)
  obtain ⟨h1, h2⟩ := window_best_iff (g.rises (mem_Ici.2 h.start) (mem_Ici.2 (h.start.trans hst.le)) hst) a b c
  exact ⟨fun hm => (existsUnique_congr (highest_iff h)).2 (h1 hm), fun hm => fun ⟨l, hl⟩ => h2 hm ⟨l, (highest_iff h l).1 hl⟩⟩

end Surpyval.OtherMeasuresWindowRows

#print axioms Surpyval.OtherMeasuresWindowRows.window_product
#print axioms Surpyval.OtherMeasuresWindowRows.spacings_window_open
#print axioms Surpyval.OtherMeasuresWindowRows.spacings_window_shut
