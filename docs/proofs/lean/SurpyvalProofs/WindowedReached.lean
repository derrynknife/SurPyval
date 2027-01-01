import SurpyvalProofs.WindowedEnds

/-!
# Every limit law is reached

The page "Proofs for Fits to Truncated Data" (`docs/proofs/truncated.rst`), the second half of its Theorem 1: "Proof that the four are reached".

* `touch_tends`: put the spread to 0 with a fixed share of the law before the time `c`. The log-likelihood tends to that share's `T`.
* `flat_near`: the spread grows with a fixed share before the windows.
* `falling_near`: `μ` runs off so that the density falls at the rate `H` at the time 0. This is one path for all four laws.
* `near_best`: outside every closed and bounded set of the half-plane there are members whose log-likelihood is as near to `B` as one likes, or above it.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.WindowedReached

open FirstPageLaw FirstPageExists WindowedLaw WindowedRows WindowedLimits WindowedEnds
open FirstPageRows hiding ell

variable {L : Law}

/-- A share of the law is before some place. -/
lemma quantile (L : Law) {w : ℝ} (h0 : 0 < w) (h1 : w < 1) : ∃ z, L.F z = w := by
  obtain ⟨a, ha⟩ := (L.bot.eventually (gt_mem_nhds h0)).exists
  obtain ⟨b, hb⟩ := (L.top.eventually (lt_mem_nhds h1)).exists
  have hab : a ≤ b := by
    by_contra hn
    have := L.F_mono (not_le.mp hn); linarith
  obtain ⟨z, -, hz⟩ := intermediate_value_Icc hab L.continuous_F.continuousOn (show w ∈ Icc (L.F a) (L.F b) from ⟨ha.le, hb.le⟩)
  exact ⟨z, hz⟩

/-! ## One time -/

section Touch

variable {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {c : ℝ}
  (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 c))

include hF hβ hm

/-- The part of a window before `x` has nearly nothing of it, where the window goes on after `x` and the law gathers at a later time. -/
lemma part_before {l x r : EReal} (hlx : l < x) (hx : x < c) (hr : x < r) : Tendsto (fun p => ch L p l x / ch L p l r) F (𝓝 0) := by
  obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (lt_min hr hx)
  have hdr : (d : EReal) ≤ r := (h2.trans_le (min_le_left _ _)).le
  have hdc : d < c := EReal.coe_lt_coe_iff.mp (h2.trans_le (min_le_right _ _))
  lift x to ℝ using ⟨ne_top_of_lt hx, ne_bot_of_gt hlx⟩
  have hxd : x < d := EReal.coe_lt_coe_iff.mp h1
  have hrt : ∃ k : ℝ, 0 < k ∧ ∀ᶠ p in F, k * p.2 ≤ rate L p d := by
    obtain ⟨k, hk, h3⟩ := gather_rate (L := L.mirror) (F := F.map turned) (m := -c) hF hβ
      (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) (neg_lt_neg hdc)
    have h3 : ∀ᶠ p in F, rate L.mirror (turned p) (-d) ≤ -(k * (turned p).2) := h3
    exact ⟨k, hk, h3.mono fun p hp => by rw [rate_turned] at hp; simp only [turned] at hp; linarith⟩
  obtain ⟨k, hk, h3⟩ := hrt
  have t : Tendsto (fun p : ℝ × ℝ => exp (-(k * (d - x) * p.2))) F (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (hβ.const_mul_atTop (mul_pos hk (sub_pos.mpr hxd)))
  refine squeeze_zero' (hF.mono fun p hp => (div_pos (ch_pos hp hlx) (ch_pos hp (hlx.trans hr))).le) ?_ t
  filter_upwards [hF, h3] with p hp h4
  rw [div_le_iff₀ (ch_pos hp (hlx.trans hr))]
  refine (ch_shift' hp hxd.le hlx.le).trans (mul_le_mul (exp_le_exp.mpr ?_) (ch_mono hp le_rfl hdr) (ch_pos hp (hlx.trans h1)).le (exp_pos _).le)
  have := mul_le_mul_of_nonneg_right h4 (sub_pos.mpr hxd).le
  linarith

lemma part_after {l x r : EReal} (hxr : x < r) (hx : (c : EReal) < x) (hl : l < x) : Tendsto (fun p => ch L p x r / ch L p l r) F (𝓝 0) := by
  have h1 := part_before (L := L.mirror) (F := F.map turned) (c := -c) hF hβ
    (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) (EReal.neg_lt_neg_iff.mpr hxr)
    (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr hx) (EReal.neg_lt_neg_iff.mpr hl)
  have h1 : Tendsto (fun p => ch L.mirror (turned p) (-r) (-x) / ch L.mirror (turned p) (-r) (-l)) F (𝓝 0) := h1
  simpa only [ch_turned] using h1

/-- A range that holds `c` with some room, where it does not end with its window: it tends to be the whole of its window. -/
lemma holds_row {row : LineRow} (h : Wide row) (he : ¬Exact row) (h1 : row.l < startOf row → startOf row < c)
    (h2 : endOf row < row.r → (c : EReal) < endOf row) : Tendsto (fun p => value L p row) F (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ he
  | within a b =>
    obtain ⟨h3, h4, h5, -⟩ := h
    simp only [startOf, endOf] at h1 h2 hlr h3 h4 h5
    have t1 : Tendsto (fun p => ch L p l a / ch L p l r) F (𝓝 0) := by
      rcases h3.eq_or_lt with rfl | h3
      · refine tendsto_const_nhds.congr fun p => ?_
        simp [ch, Law.chance]
      · exact part_before hF hβ hm h3 (h1 h3) (h4.trans_le h5)
    have t2 : Tendsto (fun p => ch L p b r / ch L p l r) F (𝓝 0) := by
      rcases h5.eq_or_lt with rfl | h5
      · refine tendsto_const_nhds.congr fun p => ?_
        simp [ch, Law.chance]
      · exact part_after hF hβ hm h5 (h2 h5) (h3.trans_lt h4)
    have t3 : Tendsto (fun p => n * log (1 - ch L p l a / ch L p l r - ch L p b r / ch L p l r)) F (𝓝 0) := by
      have := (((t1.const_sub 1).sub t2).log (by norm_num)).const_mul n
      simpa using this
    refine t3.congr' (hF.mono fun p hp => ?_)
    have p1 := (ch_pos (L := L) hp hlr)
    simp only [value]
    rw [← log_div (ch_pos hp h4).ne' p1.ne']
    congr 2
    field_simp
    simp only [ch, Law.chance]; ring

/-- What a range adds as the law gathers at a time `c` that explains it, with the share `L.F z₀` of the law before `c`: the log of that share if it ends at `c`
inside its window, the log of the rest if it starts there inside, and 0 if neither. -/
lemma touch_row {z₀ : ℝ} (hz : ∀ᶠ p in F, p.2 * c - p.1 = z₀) {row : LineRow} (hw : Wide row) (hx : ¬Exact row) (he : Explained c row) :
    Tendsto (fun p => value L p row) F (𝓝 (weight (fun row => endsAt row = c) [row] * log (L.F z₀) +
      weight (fun row => startsAt row = c) [row] * log (1 - L.F z₀))) := by
  have w0 := L.F_pos z₀
  have w1 : 0 < 1 - L.F z₀ := by linarith [L.F_lt_one z₀]
  by_cases hb : endsAt row = c
  · obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨hn, hlr, hw⟩ := hw
    cases seen with
    | «at» y => exact absurd ⟨y, rfl⟩ hx
    | within a b =>
      obtain ⟨h4, h5, h6, -⟩ := hw
      obtain ⟨hbr, e⟩ : b < r ∧ b = c := endsAt_eq_coe.mp hb
      subst e
      have hs : ¬startsAt ⟨.within a c, l, r, n⟩ = c := fun h' => h5.ne (startsAt_eq_coe.mp h').2
      simp only [weight_one (P := fun row => endsAt row = c) hb, weight_none (P := fun row => startsAt row = c) hs, zero_mul, add_zero]
      have t1 : Tendsto (fun p => ch L p a c) F (𝓝 (L.F z₀)) := by
        have := (gather_below (L := L) hF hβ hm h5).const_sub (L.F z₀)
        rw [sub_zero] at this
        refine this.congr' (hz.mono fun p hp => ?_)
        rw [← hp]; rfl
      have t2 := (gather_window (L := L) hF hβ hm (h4.trans_lt h5) hbr).log one_ne_zero
      have := ((t1.log w0.ne').sub t2).const_mul n
      rwa [log_one, sub_zero] at this
  by_cases hs : startsAt row = c
  · obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨hn, hlr, hw⟩ := hw
    cases seen with
    | «at» y => exact absurd ⟨y, rfl⟩ hx
    | within a b =>
      obtain ⟨h4, h5, h6, -⟩ := hw
      obtain ⟨hal, e⟩ : l < a ∧ a = c := startsAt_eq_coe.mp hs
      subst e
      simp only [weight_none (P := fun row => endsAt row = c) hb, weight_one (P := fun row => startsAt row = c) hs, zero_mul, zero_add]
      have t1 : Tendsto (fun p => ch L p c b) F (𝓝 (1 - L.F z₀)) := by
        refine ((gather_above (L := L) hF hβ hm h5).sub_const (L.F z₀)).congr' (hz.mono fun p hp => ?_)
        rw [← hp]; rfl
      have t2 := (gather_window (L := L) hF hβ hm hal (h5.trans_le h6)).log one_ne_zero
      have := ((t1.log w1.ne').sub t2).const_mul n
      rwa [log_one, sub_zero] at this
  · simp only [weight_none (P := fun row => endsAt row = c) hb, weight_none (P := fun row => startsAt row = c) hs, zero_mul, zero_add]
    exact holds_row hF hβ hm hw hx (fun h' => lt_of_le_of_ne (he.1 h') fun e => hs (startsAt_eq_coe.mpr ⟨h', e⟩))
      (fun h' => lt_of_le_of_ne (he.2 h') fun e => hb (endsAt_eq_coe.mpr ⟨h', e.symm⟩))

/-- The same for all rows, if none is a failure at a known time. -/
lemma touch_tends {z₀ : ℝ} (hz : ∀ᶠ p in F, p.2 * c - p.1 = z₀) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row)
    (h3 : ∀ row ∈ rows, ¬Exact row) (hex : ∀ row ∈ rows, Explained c row) : Tendsto (ell L rows) F
      (𝓝 (weight (fun row => endsAt row = c) rows * log (L.F z₀) + weight (fun row => startsAt row = c) rows * log (1 - L.F z₀))) := by
  induction rows with
  | nil =>
    simp only [weight, List.map_nil, List.sum_nil, zero_mul, add_zero]
    exact tendsto_const_nhds.congr fun p => by simp [WindowedRows.ell]
  | cons row rows ih =>
    have := (touch_row (L := L) hF hβ hm hz (h row List.mem_cons_self) (h3 row List.mem_cons_self) (hex row List.mem_cons_self)).add
      (ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (fun r hr => h3 r (List.mem_cons_of_mem _ hr)) (fun r hr => hex r (List.mem_cons_of_mem _ hr)))
    rw [weight_cons, weight_cons (fun row => startsAt row = c)]
    refine (this.congr fun p => (ell_cons L row rows p).symm).trans (le_of_eq (congrArg 𝓝 ?_))
    ring

end Touch

/-! ## Members outside every closed and bounded set -/

/-- Outside every closed and bounded set of the half-plane there is a member whose log-likelihood is above `c`. -/
def Near (L : Law) (rows : List LineRow) (c : ℝ) : Prop := ∀ K : Set (ℝ × ℝ), K ⊆ half → IsCompact K → ∃ p ∈ half, p ∉ K ∧ c < ell L rows p

lemma near_of {F : Filter (ℝ × ℝ)} [F.NeBot] (hF : ∀ᶠ p in F, p ∈ half) (hK : ∀ K : Set (ℝ × ℝ), K ⊆ half → IsCompact K → ∀ᶠ p in F, p ∉ K)
    {rows : List LineRow} {c d : ℝ} (hd : Tendsto (ell L rows) F (𝓝 d)) (hc : c < d) : Near L rows c := fun K h1 h2 => by
  obtain ⟨p, h3, h4, h5⟩ := (hF.and ((hK K h1 h2).and (hd.eventually (lt_mem_nhds hc)))).exists
  exact ⟨p, h3, h4, h5⟩

lemma leaves_top {F : Filter (ℝ × ℝ)} (h : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) (K : Set (ℝ × ℝ)) (hK : IsCompact K) : ∀ᶠ p in F, p ∉ K := by
  obtain ⟨M, hM⟩ := (hK.image continuous_snd).bddAbove
  filter_upwards [h.eventually (eventually_gt_atTop M)] with p hp hp'
  exact absurd (hM ⟨p, hp', rfl⟩) (not_le.mpr hp)

lemma leaves_left {F : Filter (ℝ × ℝ)} (h : Tendsto (fun p : ℝ × ℝ => p.1) F atBot) (K : Set (ℝ × ℝ)) (hK : IsCompact K) : ∀ᶠ p in F, p ∉ K := by
  obtain ⟨M, hM⟩ := (hK.image continuous_fst).bddBelow
  filter_upwards [h.eventually (eventually_lt_atBot M)] with p hp hp'
  exact absurd (hM ⟨p, hp', rfl⟩) (not_le.mpr hp)

lemma leaves_edge {F : Filter (ℝ × ℝ)} {a : ℝ} (h : F ≤ 𝓝 (a, 0)) (K : Set (ℝ × ℝ)) (h1 : K ⊆ half) (hK : IsCompact K) : ∀ᶠ p in F, p ∉ K :=
  h (hK.isClosed.isOpen_compl.mem_nhds fun h' => lt_irrefl (0 : ℝ) (h1 h'))

lemma near_flip {rows : List LineRow} {c : ℝ} (h : Near L.mirror (rows.map LineRow.flip) c) : Near L rows c := fun K h1 h2 => by
  have h1' : turned '' K ⊆ half := by
    rintro _ ⟨q, hq, rfl⟩
    have h3 : q ∈ half := h1 hq
    exact h3
  obtain ⟨p, h3, h4, h5⟩ := h (turned '' K) h1' (h2.image continuous_turned)
  refine ⟨turned p, h3, fun h' => h4 ⟨_, h', turned_turned p⟩, ?_⟩
  rw [← ell_flip, turned_turned]; exact h5

/-- The members with the spread `1 / b` and the place `z₀` of the time `c`, as the spread falls to 0. -/
noncomputable def toward (c z₀ : ℝ) : Filter (ℝ × ℝ) := map (fun b : ℝ => (b * c - z₀, b)) atTop

instance (c z₀ : ℝ) : (toward c z₀).NeBot := by unfold toward; infer_instance

lemma toward_top (c z₀ : ℝ) : Tendsto (fun p : ℝ × ℝ => p.2) (toward c z₀) atTop := tendsto_id

lemma toward_half (c z₀ : ℝ) : ∀ᶠ p in toward c z₀, p ∈ half := eventually_gt_atTop (0 : ℝ)

lemma toward_place (c z₀ : ℝ) : ∀ᶠ p in toward c z₀, p.2 * c - p.1 = z₀ := by
  unfold toward; rw [eventually_map]; exact Eventually.of_forall fun b => by ring

lemma toward_mode (c z₀ : ℝ) : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) (toward c z₀) (𝓝 c) := by
  have t : Tendsto (fun b : ℝ => c - z₀ * b⁻¹) atTop (𝓝 c) := by simpa using (tendsto_inv_atTop_zero.const_mul z₀).const_sub c
  refine t.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with b hb
  field_simp

lemma weight_pos {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) {P : LineRow → Prop} (hx : ∃ row ∈ rows, P row) : 0 < weight P rows := by
  obtain ⟨row, hr, hP⟩ := hx
  obtain ⟨s, t, rfl⟩ := List.append_of_mem hr
  have e : ∀ s t : List LineRow, weight P (s ++ t) = weight P s + weight P t := fun s t => by simp [weight]
  rw [e, weight_cons, weight_one hP]
  have h1 := weight_nonneg (P := P) (rows := s) fun r hr' => h r (by simp [hr'])
  have h2 := weight_nonneg (P := P) (rows := t) fun r hr' => h r (by simp [hr'])
  have := (h row hr).1
  linarith

/-- Where one time `c` is the only one that explains the rows, some row ends there inside its window, -/
lemma some_end {rows : List LineRow} {c : ℝ} (h : earliestEnd rows = c) : ∃ row ∈ rows, endsAt row = c := by
  rcases earliestEnd_mem rows with e | ⟨row, hr, e⟩
  · rw [h] at e; simp at e
  · exact ⟨row, hr, by rw [e, h]⟩

/-- and some row starts there. -/
lemma some_start {rows : List LineRow} {c : ℝ} (h : latestStart rows = c) : ∃ row ∈ rows, startsAt row = c := by
  rcases latestStart_mem rows with e | ⟨row, hr, e⟩
  · rw [h] at e; simp at e
  · exact ⟨row, hr, by rw [e, h]⟩

lemma one_time_near {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) {c : ℝ} (ha : (LimitLaw.oneTime c).Allowed rows) {d : ℝ}
    (hd : d < (LimitLaw.oneTime c).value rows) : Near L rows d := by
  -- both sides have some weight
  have u0 : 0 < weight (fun row => endsAt row = c) rows := weight_pos h (some_end ha.2.1)
  have v0 : 0 < weight (fun row => startsAt row = c) rows := weight_pos h (some_start ha.1)
  simp only [LimitLaw.value, shares] at hd
  set u := weight (fun row => endsAt row = c) rows
  set v := weight (fun row => startsAt row = c) rows
  obtain ⟨z₀, hz₀⟩ := quantile L (show 0 < u / (u + v) by positivity) ((div_lt_one (by positivity)).mpr (by linarith))
  have key := touch_tends (L := L) (toward_half c z₀) (toward_top c z₀) (toward_mode c z₀) (toward_place c z₀) h ha.2.2
    ((explained_all_iff c rows).mpr ⟨ha.1.le, ha.2.1.ge⟩)
  refine near_of (toward_half c z₀) (fun K _ h2 => leaves_top (toward_top c z₀) K h2) key ?_
  rw [hz₀, show 1 - u / (u + v) = v / (u + v) by field_simp; ring]; exact hd

lemma flat_near (T : Tame L) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (ha : LimitLaw.flat.Allowed rows) {d : ℝ}
    (hd : d < LimitLaw.flat.value rows) : Near L rows d := by
  classical
  -- a share whose terms are near the best
  have pick : ∀ u v ε : ℝ, 0 ≤ u → 0 ≤ v → 0 < ε → ∃ w : ℝ, 0 < w ∧ w < 1 ∧ shares u v - ε < u * log w + v * log (1 - w) := by
    have half0 : ∀ u ε : ℝ, 0 ≤ u → 0 < ε → ∃ w : ℝ, 0 < w ∧ w < 1 ∧ -ε < u * log w := fun u ε hu hε => by
      refine ⟨exp (-(ε / (u + 1))), exp_pos _, by rw [exp_lt_one_iff]; have : 0 < ε / (u + 1) := by positivity
                                                  linarith, ?_⟩
      rw [log_exp]
      have : u * (ε / (u + 1)) < ε := by rw [mul_div_assoc', div_lt_iff₀ (by positivity)]; nlinarith
      linarith
    intro u v ε hu hv hε
    rcases hu.eq_or_lt with rfl | hu
    · obtain ⟨w, h1, h2, h3⟩ := half0 v ε hv hε
      refine ⟨1 - w, by linarith, by linarith, ?_⟩
      rw [shares_zero_left, sub_sub_cancel]; linarith
    rcases hv.eq_or_lt with rfl | hv
    · obtain ⟨w, h1, h2, h3⟩ := half0 u ε hu.le hε
      exact ⟨w, h1, h2, by rw [shares_zero_right]; linarith⟩
    refine ⟨u / (u + v), by positivity, (div_lt_one (by positivity)).mpr (by linarith), ?_⟩
    rw [show 1 - u / (u + v) = v / (u + v) by field_simp; ring]
    unfold shares; linarith
  obtain ⟨w, h0, h1, h2⟩ := pick (weight FoundFree rows) (weight RunningFree rows) (LimitLaw.flat.value rows - d) (weight_nonneg h) (weight_nonneg h)
    (sub_pos.mpr hd)
  obtain ⟨z₀, hz₀⟩ := quantile L h0 h1
  have hF : ∀ᶠ p in map (fun b : ℝ => (-z₀, b)) (𝓝[>] 0), p ∈ half := self_mem_nhdsWithin
  have hle : map (fun b : ℝ => (-z₀, b)) (𝓝[>] 0) ≤ 𝓝 (-z₀, 0) :=
    ((by fun_prop : Continuous fun b : ℝ => (-z₀, b)).tendsto 0).mono_left nhdsWithin_le_nhds
  have key := flat_tends T hF hle h ha
  refine near_of hF (fun K h1 h2 => leaves_edge hle K h1 h2) key ?_
  rw [neg_neg, hz₀, sideTerm_sum]
  simp only [LimitLaw.value] at h2 ⊢
  linarith

lemma falling_near (T : Tame L) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) {H : ℝ} (ha : (LimitLaw.falling H).Allowed rows) {d : ℝ}
    (hd : d < (LimitLaw.falling H).value rows) : Near L rows d := by
  obtain ⟨w₀, hw₀⟩ := L.falls_somewhere
  have hH := ha.1
  set g : ℝ → ℝ × ℝ := fun w => (-w, H / -L.h' w) with hg
  have pos : ∀ w, w₀ ≤ w → 0 < -L.h' w ∧ -L.h' w₀ ≤ -L.h' w := fun w hw => by
    have := L.falls.antitone hw; constructor <;> linarith
  have hF : ∀ᶠ p in map g atTop, p ∈ half := by
    rw [eventually_map]
    filter_upwards [eventually_ge_atTop w₀] with w hw using div_pos hH (pos w hw).1
  have hb : ∀ᶠ p in map g atTop, p.2 ≤ H / -L.h' w₀ := by
    rw [eventually_map]
    filter_upwards [eventually_ge_atTop w₀] with w hw using div_le_div_of_nonneg_left hH.le (pos w₀ le_rfl).1 (pos w hw).2
  have hα : Tendsto (fun p : ℝ × ℝ => p.1) (map g atTop) atBot := tendsto_neg_atTop_atBot
  have h0 : Tendsto (fun p => rate L p 0) (map g atTop) (𝓝 (-H)) := by
    refine tendsto_const_nhds.congr' ?_
    change ∀ᶠ w in atTop, -H = rate L (g w) 0
    filter_upwards [eventually_ge_atTop w₀] with w hw
    have := (pos w hw).1.ne'
    simp only [rate, hg, mul_zero, zero_sub, neg_neg]
    rw [div_neg, neg_mul, div_mul_cancel₀ _ (by linarith [(pos w hw).1])]
  have hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) (map g atTop) atTop := fun y => by
    have t : Tendsto (fun p : ℝ × ℝ => -(H / -L.h' w₀ * |y|) + -p.1) (map g atTop) atTop :=
      tendsto_const_nhds.add_atTop (tendsto_neg_atBot_atTop.comp hα)
    refine tendsto_atTop_mono' _ ?_ t
    filter_upwards [hF, hb] with p hp h1
    have h2 := mul_le_mul_of_nonneg_right h1 (abs_nonneg y)
    have h3 := mul_le_mul_of_nonneg_left (neg_abs_le y) (le_of_lt hp)
    linarith
  have hρ : ∀ y, Tendsto (fun p => rate L p y) (map g atTop) (𝓝 (-H)) := fun y => by
    rw [tendsto_iff_ultrafilter]
    intro U hU
    obtain ⟨b, -, hb'⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := H / -L.h' w₀)).ultrafilter_le_nhds (U.map fun p => p.2) (by
      rw [le_principal_iff]
      exact hU ((hF.and hb).mono fun p hp => ⟨le_of_lt hp.1, hp.2⟩))
    exact rates_all T (hU hF) hb' (hα.mono_left hU) (h0.mono_left hU) y
  exact near_of hF (fun K _ h2 => leaves_left hα K h2) (falling_tends hF hρ hH hz h ha) hd

/-- **Theorem 1**, "the four are reached": outside every closed and bounded set of the half-plane there are members whose log-likelihood is above any number
that is below `B`. -/
theorem near_best (T : Tame L) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) {d : ℝ} (hd : (d : EReal) < best rows) : Near L rows d := by
  obtain ⟨w, hw⟩ := lt_iSup_iff.mp hd
  obtain ⟨ha, hw⟩ := lt_iSup_iff.mp hw
  have hw := EReal.coe_lt_coe_iff.mp hw
  cases w with
  | oneTime c => exact one_time_near h ha hw
  | flat => exact flat_near T h ha hw
  | falling H => exact falling_near T h ha hw
  | rising H =>
    refine near_flip (falling_near T.mirror (H := H) (fun row hr => ?_) (allowed_flip ha) (by have := limitValue_flip rows (.rising H); simp only [LimitLaw.flip] at this; rwa [this]))
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact wide_flip (h r hr')

end Surpyval.WindowedReached

#print axioms Surpyval.WindowedReached.near_best
