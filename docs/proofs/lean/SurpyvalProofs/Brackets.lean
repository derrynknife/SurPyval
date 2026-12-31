import SurpyvalProofs.StripKinds

/-!
# Counting the peaks by brackets

What the last lines of Theorem 4 and of Theorem 7 (d) of `docs/proofs/turning_count.rst` rest on. The shapes between the two ends are cut into stretches. On each there is no level
point, or at most one, with a known sign of the slope at both ends (`OneLevel`), however that is shown: by a ring, by a strip, or by one of the older kinds. Then the peaks are the stretches on which the slope of the curve goes from above 0 to below 0 (`peaks_by_brackets`).
-/

open Real Set Filter Topology

namespace Surpyval

/-- A stretch of shapes with a best rate at each, at most one level point, and none at the ends. (With slopes of different signs at the ends there is one: `level_between`, `ring_settles`.) -/
structure OneLevel (rows : List Row) (u v : ℝ) : Prop where
  start : 0 < u
  wide : u < v
  there : ∀ b ∈ Icc u v, ∃ k, 0 < k ∧ rateSum rows b k = 0
  one : ∀ b ∈ Icc u v, ∀ b' ∈ Icc u v, (∃ k, 0 < k ∧ FlatAt rows b k) → (∃ k, 0 < k ∧ FlatAt rows b' k) → b = b'
  left : ∀ k, 0 < k → ¬FlatAt rows u k
  right : ∀ k, 0 < k → ¬FlatAt rows v k

section Count

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
include h hs

omit h hs in
lemma flat_iff {b k : ℝ} (φ : ℝ) : FlatAt rows b k ↔ rateSum rows b k = 0 ∧ lineSum rows φ b k = 0 :=
  ⟨fun H => ⟨H.1, H.2 φ⟩, fun H => ⟨H.1, fun ψ => (line_same H.1 ψ φ).trans H.2⟩⟩

/-- At the best rate the likelihood bends down. -/
lemma bend_pos {b c : ℝ} (hb : 0 < b) (h0 : rateSum rows b (exp c) = 0) : 0 < bendSum rows b (exp c) := by
  obtain ⟨f', f'', F⟩ := falls_sample h hb
  have pos : ∀ c, 0 < exp c / b := fun c => div_pos (exp_pos c) hb
  have slope : ∀ c, rateSum rows b (exp c) = exp c / b * f' (exp c / b) := fun c => by
    have e := (F _ (pos c)).1.unique (hasDeriv_rateSum h hb (pos c))
    rw [e, div_mul_cancel₀ _ hb.ne']
    have := (pos c).ne'
    unfold rateSum sumRows; simp only [div_eq_mul_inv _ (exp c / b)]; rw [List.sum_map_mul_right]
    field_simp
  have f0 : f' (exp c / b) = 0 := by rw [slope] at h0; exact (mul_eq_zero.mp h0).resolve_left (pos c).ne'
  -- some row is curved
  have hc : ∃ row ∈ rows, row.Curved := by
    by_contra hc
    push Not at hc
    obtain ⟨k, -, hk, line⟩ := sample_line h hc hb
    have d : HasDerivAt (fun lam => logLik rows (scaleAt b lam) b) (-k) (exp c / b) := by
      have : HasDerivAt (fun lam : ℝ => -(k * lam)) (-k) (exp c / b) := by
        have := ((hasDerivAt_id (exp c / b)).const_mul k).neg
        rw [mul_one] at this; exact this
      exact this.congr_of_eventuallyEq ((lt_mem_nhds (pos c)).mono fun x hx => line x hx)
    have := (F _ (pos c)).1.unique d
    rw [f0] at this; linarith [hk hs]
  have bend := (F _ (pos c)).2.2.2 hc
  have d1 : HasDerivAt (fun c => rateSum rows b (exp c)) (sumRows rows fun row => row.rateTwice b (exp c)) c :=
    hasDeriv_sumRows (F := fun row c => row.inRate b (exp c)) (F' := fun row c => row.rateTwice b (exp c)) fun row hr => hasDeriv_inRate_log (h row hr) hb (exp_pos c) rfl
  have d2 : HasDerivAt (fun c => exp c / b * f' (exp c / b)) (exp c / b * f' (exp c / b) + exp c / b * (f'' (exp c / b) * (exp c / b))) c := by
    have a := (hasDerivAt_exp c).div_const b
    exact a.mul (HasDerivAt.comp c (F _ (pos c)).2.1 a)
  have e := d1.unique (d2.congr_of_eventuallyEq (Eventually.of_forall slope))
  have tw : (sumRows rows fun row => row.rateTwice b (exp c)) = rateSum rows b (exp c) - bendSum rows b (exp c) := by
    unfold rateSum bendSum; rw [← sumRows_sub]; exact sumRows_congr fun row hr => rateTwice_eq (h row hr) hb (exp_pos _)
  rw [tw, h0, f0] at e
  have := mul_pos (pos c) (pos c)
  nlinarith

/-- **One stretch.** With at most one level point on it (`OneLevel`), it has one peak if the slope of the curve goes from above 0 to below 0, and otherwise none. -/
theorem peaks_on_one_level {φ u v : ℝ} (hC : OneLevel rows u v) :
    (GoesOver rows φ u v → ∃ alpha beta, IsPeak rows alpha beta ∧ beta ∈ Ioo u v ∧ ∀ a b, IsPeak rows a b → b ∈ Icc u v → a = alpha ∧ b = beta) ∧
    (¬GoesOver rows φ u v → ∀ alpha beta, IsPeak rows alpha beta → beta ∉ Icc u v) := by
  have hu := hC.start
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => hu.trans_le hb.1
  have ex : ∀ b, ∃ c, b ∈ Icc u v → rateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : b ∈ Icc u v
    · obtain ⟨k, hk, e⟩ := hC.there b hb
      exact ⟨log k, fun _ => by rw [exp_log hk]; exact e⟩
    · exact ⟨0, fun h => absurd h hb⟩
  choose K hK using ex
  have mu : u ∈ Icc u v := ⟨le_rfl, hC.wide.le⟩
  have mv : v ∈ Icc u v := ⟨hC.wide.le, le_rfl⟩
  -- the best rate is the only one
  have only : ∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → k = exp (K b) := fun b hb k hk e => by
    by_contra hne
    have hc : log k ≠ K b := fun e => hne (by rw [← e, exp_log hk])
    have t := best_rate h hs (pos b hb) (hK b hb)
    rcases lt_or_gt_of_ne hc with lt | lt
    · have := t.2.1 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
    · have := t.2.2 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
  have contK := curve_continuous h hs pos hK
  have cont : ContinuousOn (fun b => lineSum rows φ b (exp (K b))) (Icc u v) := fun b hb =>
    ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => lineSum rows φ x.1 (exp x.2)) (near_line (pos b hb) h φ) (continuousWithinAt_id.prodMk (contK b hb))
  have der := fun b (hb : b ∈ Ioo u v) => (curve_slopes h hs (φ := φ) hu hK hb (bend_pos h hs (hu.trans hb.1) (hK b ⟨hb.1.le, hb.2.le⟩))).1
  set g : ℝ → ℝ := fun b => lineSum rows φ b (exp (K b)) with hg
  have level : ∀ b ∈ Icc u v, g b = 0 → ∃ k, 0 < k ∧ FlatAt rows b k := fun b hb e => ⟨_, exp_pos _, (flat_iff φ).mpr ⟨hK b hb, e⟩⟩
  have gu : g u ≠ 0 := fun e => hC.left _ (exp_pos _) ((flat_iff φ).mpr ⟨hK u mu, e⟩)
  have gv : g v ≠ 0 := fun e => hC.right _ (exp_pos _) ((flat_iff φ).mpr ⟨hK v mv, e⟩)
  have goes : GoesOver rows φ u v ↔ 0 < g u ∧ g v < 0 :=
    ⟨fun H => ⟨H.1 _ (exp_pos _) (hK u mu), H.2 _ (exp_pos _) (hK v mv)⟩, fun H => ⟨fun k hk e => by rw [only u mu k hk e]; exact H.1, fun k hk e => by rw [only v mv k hk e]; exact H.2⟩⟩
  have scale : ∀ {alpha beta : ℝ}, 0 < alpha → 0 < beta → beta * alpha ^ (-beta) = exp (K beta) → alpha = scaleAt beta (exp (K beta) / beta) := fun {alpha beta} ha hb e => by
    rw [← e, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb]
  -- where the peaks are
  have at0 : ∀ alpha beta, IsPeak rows alpha beta → beta ∈ Icc u v → beta * alpha ^ (-beta) = exp (K beta) ∧ g beta = 0 ∧ beta ∈ Ioo u v := fun alpha beta hp hb => by
    obtain ⟨p1, p2, p3⟩ := peak_on_curve h hp φ
    have e := only beta hb _ p1 p2
    have e0 : g beta = 0 := by rw [e] at p3; exact p3
    exact ⟨e, e0, lt_of_le_of_ne hb.1 fun hc => gu (hc ▸ e0), lt_of_le_of_ne hb.2 fun hc => gv (hc ▸ e0)⟩
  -- no change of sign on a side of the level point
  have keeps : ∀ x ∈ Icc u v, ∀ y ∈ Icc u v, x ≤ y → (∀ z ∈ Icc x y, g z ≠ 0) → (0 < g x ↔ 0 < g y) := fun x hx y hy hxy no => by
    have c : ContinuousOn g (Icc x y) := cont.mono (Icc_subset_Icc hx.1 hy.2)
    constructor <;> intro p <;> by_contra q
    · obtain ⟨z, hz, e⟩ := intermediate_value_Icc' hxy c ⟨not_lt.mp q, p.le⟩; exact no z hz e
    · obtain ⟨z, hz, e⟩ := intermediate_value_Icc hxy c ⟨not_lt.mp q, p.le⟩; exact no z hz e
  constructor
  · intro H
    obtain ⟨pu, pv⟩ := goes.mp H
    obtain ⟨b₀, hb₀, e0⟩ := intermediate_value_Icc' hC.wide.le cont ⟨pv.le, pu.le⟩
    have e0 : g b₀ = 0 := e0
    have hi : b₀ ∈ Ioo u v := ⟨lt_of_le_of_ne hb₀.1 fun e => gu (e ▸ e0), lt_of_le_of_ne hb₀.2 fun e => gv (e ▸ e0)⟩
    have single : ∀ b ∈ Icc u v, g b = 0 → b = b₀ := fun b hb e => hC.one b hb b₀ hb₀ (level b hb e) (level b₀ hb₀ e0)
    have before : ∀ b ∈ Icc u v, b < b₀ → 0 < g b := fun b hb lt =>
      (keeps u mu b hb hb.1 fun z hz e => (single z ⟨hz.1, hz.2.trans hb.2⟩ e ▸ hz.2).not_gt lt).mp pu
    have after : ∀ b ∈ Icc u v, b₀ < b → g b < 0 := fun b hb lt => by
      have ne : g b ≠ 0 := fun e => lt.ne' (single b hb e)
      refine lt_of_le_of_ne (not_lt.mp fun p => ?_) ne
      exact pv.not_gt ((keeps b hb v mv hb.2 fun z hz e => (single z ⟨hb.1.trans hz.1, hz.2⟩ e ▸ hz.1).not_gt lt).mp p)
    have p0 := pos b₀ hb₀
    have a0 : 0 < scaleAt b₀ (exp (K b₀) / b₀) := scaleAt_pos (div_pos (exp_pos _) p0)
    have r0 : b₀ * scaleAt b₀ (exp (K b₀) / b₀) ^ (-b₀) = exp (K b₀) := by rw [rate_scaleAt p0 (div_pos (exp_pos _) p0)]; field_simp
    have high : ∀ b ∈ Ioo u v, b ≠ b₀ → (sumRows rows fun row => row.valueAt b (exp (K b))) < sumRows rows fun row => row.valueAt b₀ (exp (K b₀)) := fun b hb hne => by
      rcases lt_or_gt_of_ne hne with lt | lt
      · have m : StrictMonoOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc b b₀) := by
          refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (der x ⟨hb.1.trans_le hx.1, hx.2.trans_lt hi.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
          rw [interior_Icc] at hx
          rw [(der x ⟨hb.1.trans hx.1, hx.2.trans hi.2⟩).deriv]
          exact before x ⟨(hb.1.trans hx.1).le, (hx.2.trans hi.2).le⟩ hx.2
        exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
      · have m : StrictAntiOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc b₀ b) := by
          refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (der x ⟨hi.1.trans_le hx.1, hx.2.trans_lt hb.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
          rw [interior_Icc] at hx
          rw [(der x ⟨hi.1.trans hx.1, hx.2.trans hb.2⟩).deriv]
          exact after x ⟨(hi.1.trans hx.1).le, (hx.2.trans hb.2).le⟩ hx.1
        exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
    refine ⟨scaleAt b₀ (exp (K b₀) / b₀), b₀, ⟨a0, p0, ?_⟩, hi, fun a b hp hb => ?_⟩
    · filter_upwards [(continuous_fst.tendsto (scaleAt b₀ (exp (K b₀) / b₀), b₀)).eventually (Ioi_mem_nhds a0), (continuous_snd.tendsto (scaleAt b₀ (exp (K b₀) / b₀), b₀)).eventually (Ioo_mem_nhds hi.1 hi.2)] with q q1 q2 hne
      have q1 : 0 < q.1 := q1
      have qb := pos q.2 ⟨q2.1.le, q2.2.le⟩
      rw [value_at h q1 qb, value_at h a0 p0, r0, log_exp]
      have t := best_rate h hs qb (hK q.2 ⟨q2.1.le, q2.2.le⟩)
      by_cases c : log (q.2 * q.1 ^ (-q.2)) = K q.2
      · rw [c]
        refine high q.2 q2 fun e => hne ?_
        have e1 : q.2 * q.1 ^ (-q.2) = exp (K q.2) := by rw [← c, exp_log (mul_pos qb (rpow_pos_of_pos q1 _))]
        have := scale q1 qb e1
        rw [e] at this
        exact Prod.ext this e
      · refine (t.1 _ c).trans_le ?_
        by_cases e : q.2 = b₀
        · rw [e]
        · exact (high q.2 q2 e).le
    · obtain ⟨e1, e2, -⟩ := at0 a b hp hb
      have e := single b hb e2
      exact ⟨by rw [scale hp.1 hp.2.1 e1, e], e⟩
  · intro hno alpha beta hp hb
    obtain ⟨e1, e2, hi⟩ := at0 alpha beta hp hb
    have single : ∀ b ∈ Icc u v, g b = 0 → b = beta := fun b hb' e => hC.one b hb' beta hb (level b hb' e) (level beta hb e2)
    have ea := scale hp.1 hp.2.1 e1
    have p0 := pos beta hb
    have cK := contK.continuousAt (Icc_mem_nhds hi.1 hi.2)
    have way : Tendsto (fun b => (scaleAt b (exp (K b) / b), b)) (𝓝 beta) (𝓝 (alpha, beta)) := by
      have c : ContinuousAt (fun b => scaleAt b (exp (K b) / b)) beta :=
        ((cK.rexp).div continuousAt_id p0.ne').rpow (continuousAt_const.div continuousAt_id p0.ne') (Or.inl (div_pos (exp_pos _) p0).ne')
      have t := c.tendsto
      simp only [← ea] at t
      exact t.prodMk_nhds tendsto_id
    -- next to the peak the curve is lower
    have low : ∀ᶠ b in 𝓝 beta, b ∈ Ioo u v ∧ (b ≠ beta → (sumRows rows fun row => row.valueAt b (exp (K b))) < sumRows rows fun row => row.valueAt beta (exp (K beta))) := by
      filter_upwards [way.eventually hp.2.2, Ioo_mem_nhds hi.1 hi.2] with b hb1 hb2
      refine ⟨hb2, fun ne => ?_⟩
      have qb := hu.trans hb2.1
      have less := hb1 fun e => ne (congrArg Prod.snd e)
      have ab : 0 < scaleAt b (exp (K b) / b) := scaleAt_pos (div_pos (exp_pos _) qb)
      rw [value_at h ab qb, value_at h hp.1 p0, rate_scaleAt qb (div_pos (exp_pos _) qb), mul_div_cancel₀ _ qb.ne', e1, log_exp, log_exp] at less
      exact less
    refine hno (goes.mpr ⟨?_, ?_⟩)
    · -- if it falls up to the peak
      by_contra hc
      obtain ⟨b, ⟨hb2, less⟩, hb3⟩ := ((low.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Iio beta))).exists
      have hb3 : b < beta := hb3
      have neg : ∀ x ∈ Icc u v, x < beta → g x < 0 := fun x hx lt =>
        lt_of_le_of_ne (not_lt.mp fun p => hc ((keeps u mu x hx hx.1 fun z hz e => (single z ⟨hz.1, hz.2.trans hx.2⟩ e ▸ hz.2).not_gt lt).mpr p)) fun e => lt.ne (single x hx e)
      have m : StrictAntiOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc b beta) := by
        refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (der x ⟨hb2.1.trans_le hx.1, hx.2.trans_lt hi.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(der x ⟨hb2.1.trans hx.1, hx.2.trans hi.2⟩).deriv]
        exact neg x ⟨(hb2.1.trans hx.1).le, (hx.2.trans hi.2).le⟩ hx.2
      exact lt_asymm (less hb3.ne) (m ⟨le_rfl, hb3.le⟩ ⟨hb3.le, le_rfl⟩ hb3)
    · -- if it rises from the peak on
      by_contra hc
      have pv : 0 < g v := lt_of_le_of_ne (not_lt.mp hc) gv.symm
      obtain ⟨b, ⟨hb2, less⟩, hb3⟩ := ((low.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi beta))).exists
      have hb3 : beta < b := hb3
      have up : ∀ x ∈ Icc u v, beta < x → 0 < g x := fun x hx lt =>
        (keeps x hx v mv hx.2 fun z hz e => (single z ⟨hx.1.trans hz.1, hz.2⟩ e ▸ hz.1).not_gt lt).mpr pv
      have m : StrictMonoOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc beta b) := by
        refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (der x ⟨hi.1.trans_le hx.1, hx.2.trans_lt hb2.2⟩).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(der x ⟨hi.1.trans hx.1, hx.2.trans hb2.2⟩).deriv]
        exact up x ⟨(hi.1.trans hx.1).le, (hx.2.trans hb2.2).le⟩ hx.1
      exact lt_asymm (less hb3.ne') (m ⟨le_rfl, hb3.le⟩ ⟨hb3.le, le_rfl⟩ hb3)

omit h hs in
/-- **The peaks are the stretches that go over**, from one point to another. The shapes from `e m` to `e n` are cut into stretches, and `G` says of each whether it holds a peak. If it does there is one, inside; if not there is none. Then there are as many peaks with a shape from `e m` to `e n` as there are stretches with `G`. -/
theorem peaks_in_stretches (e : ℕ → ℝ) {m n : ℕ} (hn : m < n) (order : ∀ i, m ≤ i → i < n → e i < e (i + 1))
    (G : ℕ → Prop) (goes : ∀ i, m ≤ i → i < n → G i → ∃ alpha beta, IsPeak rows alpha beta ∧ beta ∈ Ioo (e i) (e (i + 1)) ∧ ∀ a b, IsPeak rows a b → b ∈ Icc (e i) (e (i + 1)) → a = alpha ∧ b = beta)
    (none : ∀ i, m ≤ i → i < n → ¬G i → ∀ alpha beta, IsPeak rows alpha beta → beta ∉ Icc (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2 ∧ p.2 ∈ Icc (e m) (e n)}.encard = {i | m ≤ i ∧ i < n ∧ G i}.encard := by
  classical
  have up : ∀ i j, m ≤ i → i ≤ j → j ≤ n → e i ≤ e j := fun i j hi hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega) (by omega)).le
  have ex : ∀ i, ∃ p : ℝ × ℝ, i ∈ {i | m ≤ i ∧ i < n ∧ G i} →
      IsPeak rows p.1 p.2 ∧ p.2 ∈ Ioo (e i) (e (i + 1)) ∧ ∀ a b, IsPeak rows a b → b ∈ Icc (e i) (e (i + 1)) → a = p.1 ∧ b = p.2 := fun i => by
    by_cases hi : i ∈ {i | m ≤ i ∧ i < n ∧ G i}
    · obtain ⟨a, b, h1, h2, h3⟩ := goes i hi.1 hi.2.1 hi.2.2
      exact ⟨(a, b), fun _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨(0, 0), fun h => absurd h hi⟩
  choose p hp using ex
  have im : {p : ℝ × ℝ | IsPeak rows p.1 p.2 ∧ p.2 ∈ Icc (e m) (e n)} = p '' {i | m ≤ i ∧ i < n ∧ G i} := by
    ext q
    constructor
    · rintro ⟨hq, lo, hi⟩
      have find : ∀ k, m ≤ k → k ≤ n → q.2 ≤ e k → (∃ i, m ≤ i ∧ i < k ∧ q.2 ∈ Icc (e i) (e (i + 1))) ∨ q.2 = e m := fun k hk => by
        induction k, hk using Nat.le_induction with
        | base => exact fun _ hm => Or.inr (le_antisymm hm lo)
        | succ k hk ih =>
          intro hm hq'
          rcases le_total q.2 (e k) with c | c
          · rcases ih (by omega) c with ⟨i, h0, hi, k⟩ | k
            · exact Or.inl ⟨i, h0, by omega, k⟩
            · exact Or.inr k
          · exact Or.inl ⟨k, hk, by omega, c, hq'⟩
      obtain ⟨i, h0, hin, hi⟩ : ∃ i, m ≤ i ∧ i < n ∧ q.2 ∈ Icc (e i) (e (i + 1)) := by
        rcases find n hn.le le_rfl hi with k | k
        · exact k
        · exact ⟨m, le_rfl, hn, k.ge, k.le.trans (order m le_rfl hn).le⟩
      have hG : G i := by by_contra hc; exact none i h0 hin hc _ _ hq hi
      refine ⟨i, ⟨h0, hin, hG⟩, ?_⟩
      obtain ⟨e1, e2⟩ := (hp i ⟨h0, hin, hG⟩).2.2 _ _ hq hi
      exact (Prod.ext e1 e2).symm
    · rintro ⟨i, hi, rfl⟩
      have := (hp i hi).2.1
      exact ⟨(hp i hi).1, (up m i le_rfl hi.1 hi.2.1.le).trans this.1.le, this.2.le.trans (up (i + 1) n (by have := hi.1; omega) hi.2.1 le_rfl)⟩
  have inj : InjOn p {i | m ≤ i ∧ i < n ∧ G i} := by
    have apart : ∀ i j, i < j → j < n → i ∈ {i | m ≤ i ∧ i < n ∧ G i} → j ∈ {i | m ≤ i ∧ i < n ∧ G i} → p i ≠ p j := fun i j hij hj hi hj' e' => by
      have h1 := (hp i hi).2.1.2
      have h2 := (hp j hj').2.1.1
      have h3 := up (i + 1) j (by have := hi.1; omega) hij hj.le
      rw [e'] at h1; linarith
    intro i hi j hj e'
    rcases lt_trichotomy i j with k | k | k
    · exact absurd e' (apart i j k hj.2.1 hi hj)
    · exact k
    · exact absurd e'.symm (apart j i k hi.2.1 hj hi)
  rw [im, inj.encard_image]

omit hs in
/-- With no level point before the first end or after the last, these are all the peaks. -/
theorem peaks_by_stretches (e : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (small : ∀ b k, 0 < b → b < e 0 → 0 < k → ¬FlatAt rows b k) (large : ∀ b k, e n < b → 0 < k → ¬FlatAt rows b k)
    (G : ℕ → Prop) (goes : ∀ i < n, G i → ∃ alpha beta, IsPeak rows alpha beta ∧ beta ∈ Ioo (e i) (e (i + 1)) ∧ ∀ a b, IsPeak rows a b → b ∈ Icc (e i) (e (i + 1)) → a = alpha ∧ b = beta)
    (none : ∀ i < n, ¬G i → ∀ alpha beta, IsPeak rows alpha beta → beta ∉ Icc (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ G i}.encard := by
  have := peaks_in_stretches e hn (fun i _ => order i) G (fun i _ => goes i) fun i _ => none i
  simp only [Nat.zero_le, true_and] at this
  rw [← this]
  congr 1
  ext q
  refine ⟨fun hq => ⟨hq, ?_⟩, fun hq => hq.1⟩
  have hq : IsPeak rows q.1 q.2 := hq
  have flat := peak_flatAt h hq
  have k0 : 0 < q.2 * q.1 ^ (-q.2) := mul_pos hq.2.1 (rpow_pos_of_pos hq.1 _)
  exact ⟨by by_contra hc; exact small _ _ hq.2.1 (not_le.mp hc) k0 flat, by by_contra hc; exact large _ _ (not_le.mp hc) k0 flat⟩

/-- **The peaks by brackets.** Each stretch between two ends has no level point, or one, or is a strip of the third kind of `CurvePeaks`; and there is none before the first end or after the last. Then there are exactly as many peaks
as stretches of the last two sorts on which the slope of the curve goes from above 0 to below 0. -/
theorem peaks_by_brackets (e φ : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (small : ∀ b k, 0 < b → b < e 0 → 0 < k → ¬FlatAt rows b k) (large : ∀ b k, e n < b → 0 < k → ¬FlatAt rows b k)
    (strips : ∀ i < n, FirstKind rows (e i) (e (i + 1)) ∨ OneLevel rows (e i) (e (i + 1)) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard =
      {i | i < n ∧ (OneLevel rows (e i) (e (i + 1)) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}.encard := by
  refine peaks_by_stretches h e hn order small large _ (fun i _ hi => ?_) fun i hi hno alpha beta hp hb => ?_
  · rcases hi.1 with k | k
    · exact (peaks_on_one_level h hs k).1 hi.2
    · exact (peaks_on_strip h hs k).1 hi.2
  · rcases strips i hi with k | k | k
    · exact k beta hb _ (mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _)) (peak_flatAt h hp)
    · exact (peaks_on_one_level h hs k).2 (fun g => hno ⟨Or.inl k, g⟩) _ _ hp hb
    · exact (peaks_on_strip h hs k).2 (fun g => hno ⟨Or.inr k, g⟩) _ _ hp hb

end Count

end Surpyval

#print axioms Surpyval.peaks_in_stretches
#print axioms Surpyval.peaks_by_brackets
