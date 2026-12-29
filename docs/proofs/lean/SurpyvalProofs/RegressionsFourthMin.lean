import SurpyvalProofs.RegressionsFourth

/-!
# The fourth derivatives of the curves: the extreme values under the odds

Lemma 6 of `docs/proofs/regressions.rst`, the bounds of `ψ''''` and `λ''''` for the smallest extreme value under the odds (`fourth_odds_min`) and the largest, its mirror image (`fourth_odds_max`), at every `v`. With `w = e^v` and `h = w / (e^w - 1)` both are polynomials in `w` and `h`, and `1 / h` is at least the first terms of its series. What is left is that polynomials with coefficients above 0 are above 0.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsFourthMin

open Surpyval.RegressionsLaw Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsConjugate Surpyval.RegressionsNumbers Surpyval.RegressionsFourth

/-- The slope of `h`, by `v`. -/
def mn1 (w h : ℝ) : ℝ := h * (1 - w - h)
/-- The next. -/
def mn2 (w h : ℝ) : ℝ := mn1 w h * (1 - w - h) + h * (-w - mn1 w h)
/-- `ψ''''`. -/
def mnPsi (w h : ℝ) : ℝ := (w + h) * ((1 - h) ^ 3 + 3 * (1 - h) * -mn1 w h + -mn2 w h)
/-- `λ''''`. -/
def mnLam (w h : ℝ) : ℝ := -(mn2 w h * (1 - w - h) + 2 * mn1 w h * (-w - mn1 w h) + h * (-w - mn2 w h))

set_option maxHeartbeats 4000000 in
/-- `w ≤ 1`. -/
lemma min_numbers_a {z y : ℝ} (hz : 0 ≤ z) (hy : 0 ≤ y) :
    -1.25 ≤ mnPsi (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) ∧ mnPsi (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) ≤ 1.25 ∧
    -4 ≤ mnLam (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) ∧ mnLam (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) ≤ 4 := by
  have Q0 : 0 < 24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41 := by positivity
  have D : 0 < 4 * (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41) ^ 4 * (1 + z) ^ 4 := by positivity
  have key : ∀ {x N : ℝ}, 0 ≤ N → x * (4 * (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41) ^ 4 * (1 + z) ^ 4) = N → 0 ≤ x := fun h0 h => nonneg_of_mul_nonneg_left (h.symm ▸ h0) D
  have psi_up_a : 0 ≤ 1.25 - mnPsi (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) := by
    refine key (N := 1658880*z^16*y^4 + 5308416*z^16*y^3 + 15261696*z^16*y^2 + 5308416*z^16*y + 1658880*z^16 + 25214976*z^15*y^4 + 92233728*z^15*y^3 + 248168448*z^15*y^2 + 90906624*z^15*y
       + 29196288*z^15 + 179159040*z^14*y^4 + 736985088*z^14*y^3 + 1887639552*z^14*y^2 + 726368256*z^14*y + 240261120*z^14 + 789626880*z^13*y^4 + 3606681600*z^13*y^3
       + 8910176256*z^13*y^2 + 3592470528*z^13*y + 1226575872*z^13 + 2415329280*z^12*y^4 + 12126025728*z^12*y^3 + 29195320320*z^12*y^2 + 12299876352*z^12*y + 4345604352*z^12
       + 5434490880*z^11*y^4 + 29741838336*z^11*y^3 + 70363302912*z^11*y^2 + 30881475072*z^11*y + 11321321472*z^11 + 9299017728*z^10*y^4 + 55099478016*z^10*y^3
       + 128922668928*z^10*y^2 + 58738441728*z^10*y + 22415485056*z^10 + 12335431680*z^9*y^4 + 78684604416*z^9*y^3 + 183004565760*z^9*y^2 + 86189403264*z^9*y + 34366059264*z^9
       + 12809871360*z^8*y^4 + 87543244800*z^8*y^3 + 203143614336*z^8*y^2 + 98369839872*z^8*y + 41168856032*z^8 + 10437672960*z^7*y^4 + 76114722816*z^7*y^3 + 176654877696*z^7*y^2
       + 87329090784*z^7*y + 38584910528*z^7 + 6642155520*z^6*y^4 + 51509551104*z^6*y^3 + 119704262400*z^6*y^2 + 59814375072*z^6*y + 28118782256*z^6 + 3260694528*z^5*y^4
       + 26815408128*z^5*y^3 + 62371358208*z^5*y^2 + 31043716704*z^5*y + 15701553840*z^5 + 1207664640*z^4*y^4 + 10508617728*z^4*y^3 + 24404260608*z^4*y^2 + 11820399648*z^4*y
       + 6545657541*z^4 + 325140480*z^3*y^4 + 2988748800*z^3*y^3 + 6892922880*z^3*y^2 + 3119005344*z^3*y + 1949959344*z^3 + 59719680*z^2*y^4 + 579391488*z^2*y^3
       + 1313698176*z^2*y^2 + 510854112*z^2*y + 384689986*z^2 + 6635520*z*y^4 + 67958784*z*y^3 + 148656384*z*y^2 + 39493536*z*y + 43331320*z + 331776*y^4 + 3594240*y^3
       + 7302528*y^2 + 98400*y + 1912705) (by positivity) ?_
    unfold mnPsi mn2 mn1; field_simp; ring
  have psi_low_a : 0 ≤ 1.25 + mnPsi (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) := by
    refine key (N := 1658880*z^16*y^4 + 7962624*z^16*y^3 + 4644864*z^16*y^2 + 7962624*z^16*y + 1658880*z^16 + 27869184*z^15*y^4 + 126738432*z^15*y^3 + 90243072*z^15*y^2 + 141336576*z^15*y
       + 30523392*z^15 + 218972160*z^14*y^4 + 957284352*z^14*y^3 + 811358208*z^14*y^2 + 1181343744*z^14*y + 264591360*z^14 + 1068318720*z^13*y^4 + 4553349120*z^13*y^3
       + 4495233024*z^13*y^2 + 6171697152*z^13*y + 1434267648*z^13 + 3622993920*z^12*y^4 + 15254894592*z^12*y^3 + 17214888960*z^12*y^2 + 22554298368*z^12*y + 5441165568*z^12
       + 9057484800*z^11*y^4 + 38131789824*z^11*y^3 + 48392875008*z^11*y^2 + 61128165888*z^11*y + 15316558848*z^11 + 17269604352*z^10*y^4 + 73473675264*z^10*y^3
       + 103409868672*z^10*y^2 + 127076570112*z^10*y + 33088454784*z^10 + 25619742720*z^9*y^4 + 111170340864*z^9*y^3 + 171484335360*z^9*y^2 + 206651995776*z^9*y + 55949208576*z^9
       + 29889699840*z^8*y^4 + 133308426240*z^8*y^3 + 223160241024*z^8*y^2 + 265612877568*z^8*y + 74820632288*z^8 + 27517501440*z^7*y^4 + 126945460224*z^7*y^3
       + 228757976064*z^7*y^2 + 270660117216*z^7*y + 79380679552*z^7 + 19926466560*z^6*y^4 + 95566749696*z^6*y^3 + 184163362560*z^6*y^2 + 217871038368*z^6*y + 66578969904*z^6
       + 11231281152*z^5*y^4 + 56218724352*z^5*y^3 + 115243679232*z^5*y^2 + 137043724896*z^5*y + 43671905520*z^5 + 4830658560*z^4*y^4 + 25311578112*z^4*y^3 + 54962986752*z^4*y^2
       + 66015343392*z^4*y + 21957428229*z^4 + 1532805120*z^3*y^4 + 8425451520*z^3*y^3 + 19316275200*z^3*y^2 + 23535635616*z^3*y + 8178485496*z^3 + 338411520*z^2*y^4
       + 1954271232*z^2*y^3 + 4718162304*z^2*y^2 + 5854956768*z^2*y + 2127766234*z^2 + 46448640*z*y^4 + 282064896*z*y^3 + 715689216*z*y^2 + 907783584*z*y + 345383120*z
       + 2985984*y^4 + 19077120*y^3 + 50792832*y^2 + 66065760*y + 26344905) (by positivity) ?_
    unfold mnPsi mn2 mn1; field_simp; ring
  have lam_up_a : 0 ≤ 4 - mnLam (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) := by
    refine key (N := 5308416*z^16*y^4 + 22560768*z^16*y^3 + 26542080*z^16*y^2 + 22560768*z^16*y + 5308416*z^16 + 84934656*z^15*y^4 + 362299392*z^15*y^3 + 454533120*z^15*y^2 + 391495680*z^15*y
       + 94887936*z^15 + 637009920*z^14*y^4 + 2738700288*z^14*y^3 + 3652853760*z^14*y^2 + 3192238080*z^14*y + 797368320*z^14 + 2972712960*z^13*y^4 + 12933955584*z^13*y^3
       + 18288986112*z^13*y^2 + 16236785664*z^13*y + 4181815296*z^13 + 9661317120*z^12*y^4 + 42705321984*z^12*y^3 + 63856152576*z^12*y^2 + 57663719424*z^12*y + 15321655296*z^12
       + 23187161088*z^11*y^4 + 104508997632*z^11*y^3 + 164870553600*z^11*y^2 + 151627272192*z^11*y + 41588476416*z^11 + 42509795328*z^10*y^4 + 196038475776*z^10*y^3
       + 325627305984*z^10*y^2 + 305380725504*z^10*y + 86517387264*z^10 + 60728279040*z^9*y^4 + 287447187456*z^9*y^3 + 501837465600*z^9*y^2 + 480543887616*z^9*y + 140719828608*z^9
       + 68319313920*z^8*y^4 + 332866879488*z^8*y^3 + 609883582464*z^8*y^2 + 597090954240*z^8*y + 180859136896*z^8 + 60728279040*z^7*y^4 + 305349378048*z^7*y^3
       + 586401472512*z^7*y^2 + 587758071552*z^7*y + 184296965856*z^7 + 42509795328*z^6*y^4 + 221088890880*z^6*y^3 + 444563251200*z^6*y^2 + 456819484416*z^6*y + 148406124032*z^6
       + 23187161088*z^5*y^4 + 124987539456*z^5*y^3 + 262927669248*z^5*y^2 + 277371254016*z^5*y + 93443983200*z^5 + 9661317120*z^4*y^4 + 54068871168*z^4*y^3 + 118913495040*z^4*y^2
       + 128968340736*z^4*y + 45100166448*z^4 + 2972712960*z^3*y^4 + 17297915904*z^3*y^3 + 39752957952*z^3*y^2 + 44387763456*z^3*y + 16129196640*z^3 + 637009920*z^2*y^4
       + 3858776064*z^2*y^3 + 9262964736*z^2*y^2 + 10663469568*z^2*y + 4030668320*z^2 + 84934656*z*y^4 + 536150016*z*y^3 + 1343969280*z*y^2 + 1597343232*z*y + 628786272*z
       + 5308416*y^4 + 34947072*y^3 + 91459584*y^2 + 112380672*y + 46125232) (by positivity) ?_
    unfold mnLam mn2 mn1; field_simp; ring
  have lam_low_a : 0 ≤ 4 + mnLam (1 / (1 + z)) (24*(z + 1)^3 / (24*y*z^3 + 72*y*z^2 + 72*y*z + 24*y + 24*z^3 + 84*z^2 + 100*z + 41)) := by
    refine key (N := 5308416*z^16*y^4 + 19906560*z^16*y^3 + 37158912*z^16*y^2 + 19906560*z^16*y + 5308416*z^16 + 84934656*z^15*y^4 + 338411520*z^15*y^3 + 628383744*z^15*y^2 + 351682560*z^15*y
       + 96215040*z^15 + 637009920*z^14*y^4 + 2682961920*z^14*y^3 + 4983939072*z^14*y^2 + 2912440320*z^14*y + 818159616*z^14 + 2972712960*z^13*y^4 + 13178142720*z^13*y^3
       + 24608323584*z^13*y^2 + 15008550912*z^13*y + 4332883968*z^13 + 9661317120*z^12*y^4 + 44913623040*z^12*y^3 + 84656517120*z^12*y^2 + 53869639680*z^12*y + 15996008448*z^12
       + 23187161088*z^11*y^4 + 112686612480*z^11*y^3 + 215149215744*z^11*y^2 + 142803578880*z^11*y + 43652740608*z^11 + 42509795328*z^10*y^4 + 215395614720*z^10*y^3
       + 417836814336*z^10*y^2 + 289227312384*z^10*y + 91095220224*z^10 + 60728279040*z^9*y^4 + 320088637440*z^9*y^3 + 632527017984*z^9*y^2 + 456548589312*z^9*y + 148289028480*z^9
       + 68319313920*z^8*y^4 + 373858467840*z^8*y^3 + 754288754688*z^8*y^2 + 567653741568*z^8*y + 190307225728*z^8 + 60728279040*z^7*y^4 + 344443207680*z^7*y^3
       + 710919659520*z^7*y^2 + 557807394048*z^7*y + 193192922400*z^7 + 42509795328*z^6*y^4 + 249555271680*z^6*y^3 + 527813148672*z^6*y^2 + 431773838592*z^6*y + 154626682880*z^6
       + 23187161088*z^5*y^4 + 140721684480*z^5*y^3 + 305440450560*z^5*y^2 + 260508559104*z^5*y + 96551086752*z^5 + 9661317120*z^4*y^4 + 60555755520*z^4*y^3 + 135061696512*z^4*y^2
       + 120106036992*z^4*y + 46109708016*z^4 + 2972712960*z^3*y^4 + 19227525120*z^3*y^3 + 44116475904*z^3*y^2 + 40907087616*z^3*y + 16281826848*z^3 + 637009920*z^2*y^4
       + 4248944640*z^2*y^3 + 10038988800*z^2*y^2 + 9707125248*z^2*y + 4009191584*z^2 + 84934656*z*y^4 + 583925760*z*y^3 + 1421936640*z*y^2 + 1433943552*z*y + 615099936*z
       + 5308416*y^4 + 37601280*y^3 + 94445568*y^2 + 99344640*y + 44299120) (by positivity) ?_
    unfold mnLam mn2 mn1; field_simp; ring
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

set_option maxHeartbeats 4000000 in
/-- `w ≥ 1`. -/
lemma min_numbers_b {z y : ℝ} (hz : 0 ≤ z) (hy : 0 ≤ y) :
    -1.25 ≤ mnPsi (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) ∧ mnPsi (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) ≤ 1.25 + 2.5 * (1 + z) ∧
    -4 ≤ mnLam (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) ∧ mnLam (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) ≤ 4 := by
  have Q0 : 0 < 720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237 := by positivity
  have D : 0 < 4 * (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237) ^ 4 := by positivity
  have key : ∀ {x N : ℝ}, 0 ≤ N → x * (4 * (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237) ^ 4) = N → 0 ≤ x := fun h0 h => nonneg_of_mul_nonneg_left (h.symm ▸ h0) D
  have psi_up_b : 0 ≤ 1.25 + 2.5 * (1 + z) - mnPsi (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) := by
    refine key (N := 6*z^21 + 275*z^20 + 6376*z^19 + 102458*z^18 + 1262034*z^17 + 17280*z^16*y + 12461967*z^16 + 601920*z^15*y + 101452896*z^15 + 10635840*z^14*y + 694865688*z^14
       + 133064640*z^13*y + 4062848124*z^13 + 1261529280*z^12*y + 20491366662*z^12 + 18662400*z^11*y^2 + 9379160640*z^11*y + 89802847600*z^11 + 444787200*z^10*y^2
       + 56295362880*z^10*y + 343591048028*z^10 + 5399654400*z^9*y^2 + 278321215680*z^9*y + 1150560430948*z^9 + 48830169600*z^8*y^2 + 1145501196480*z^8*y + 3373930012374*z^8
       + 309907814400*z^7*y^2 + 3950840180160*z^7*y + 8652590386272*z^7 + 8957952000*z^6*y^3 + 1464830438400*z^6*y^2 + 11455388303040*z^6*y + 19333765933848*z^6
       + 114960384000*z^5*y^3 + 5388058828800*z^5*y^2 + 27861354043200*z^5*y + 37361860097118*z^5 + 753960960000*z^4*y^3 + 15403776998400*z^4*y^2 + 56460782859840*z^4*y
       + 61590982937511*z^4 + 4419256320000*z^3*y^3 + 33352862745600*z^3*y^2 + 94310911131840*z^3*y + 84309891455208*z^3 + 7420170240000*z^2*y^3 + 58162834598400*z^2*y^2
       + 125717854610880*z^2*y + 90533049934394*z^2 + 1612431360000*z*y^4 + 20739151872000*z*y^3 + 77256986112000*z*y^2 + 118835072239680*z*y + 67248754489834*z
       + 2956124160000*y^4 + 21390096384000*y^3 + 53594490585600*y^2 + 54708734082240*y + 24964799413211) (by positivity) ?_
    unfold mnPsi mn2 mn1; field_simp; ring
  have psi_low_b : 0 ≤ 1.25 + mnPsi (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) := by
    refine key (N := 4*z^21 + 185*z^20 + 4324*z^19 + 65142*z^18 + 722016*z^17 + 11520*z^16*y + 6410133*z^16 + 406080*z^15*y + 48171504*z^15 + 7248960*z^14*y + 317286312*z^14 + 81005760*z^13*y
       + 1869289176*z^13 + 674377920*z^12*y + 9935210738*z^12 + 12441600*z^11*y^2 + 4638116160*z^11*y + 47615617240*z^11 + 301708800*z^10*y^2 + 27626713920*z^10*y
       + 204571244612*z^10 + 3713817600*z^9*y^2 + 144795625920*z^9*y + 781266503952*z^9 + 26379302400*z^8*y^2 + 668610832320*z^8*y + 2626147149426*z^8 + 156838809600*z^7*y^2
       + 2685801666240*z^7*y + 7681028902128*z^7 + 5971968000*z^6*y^3 + 817954329600*z^6*y^2 + 9206304212160*z^6*y + 19276533948072*z^6 + 79128576000*z^5*y^3
       + 3535740979200*z^5*y^2 + 26377055438400*z^5*y + 40751293274052*z^5 + 530012160000*z^4*y^3 + 12466277913600*z^4*y^2 + 61507569936960*z^4*y + 70677015893589*z^4
       + 1313832960000*z^3*y^3 + 35176496486400*z^3*y^2 + 111805876186560*z^3*y + 96604770561892*z^3 + 10958561280000*z^2*y^3 + 68723320665600*z^2*y^2 + 147530746768320*z^2*y
       + 97593883804406*z^2 + 1074954240000*z*y^4 + 19198384128000*z*y^3 + 80993354112000*z*y^2 + 125791209587520*z*y + 65040369124336*z + 2418647040000*y^4 + 15546525696000*y^3
       + 41594262566400*y^2 + 54317643370560*y + 21863543958009) (by positivity) ?_
    unfold mnPsi mn2 mn1; field_simp; ring
  have lam_up_b : 0 ≤ 4 - mnLam (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) := by
    refine key (N := 16*z^20 + 704*z^19 + 12832*z^18 + 150336*z^17 + 1393488*z^16 + 46080*z^15*y + 11565504*z^15 + 1520640*z^14*y + 90374592*z^14 + 19353600*z^13*y + 658764096*z^13
       + 173168640*z^12*y + 4338126048*z^12 + 1388759040*z^11*y + 25141004864*z^11 + 49766400*z^10*y^2 + 10368691200*z^10*y + 126448477696*z^10 + 1094860800*z^9*y^2
       + 68810388480*z^9*y + 548494868672*z^9 + 7912857600*z^8*y^2 + 391118284800*z^8*y + 2043938409696*z^8 + 59719680000*z^7*y^2 + 1856008442880*z^7*y + 6512052679488*z^7
       + 425801318400*z^6*y^2 + 7246862945280*z^6*y + 17603899942464*z^6 + 23887872000*z^5*y^3 + 2348476416000*z^5*y^2 + 23063758940160*z^5*y + 39878509854144*z^5
       + 262766592000*z^4*y^3 + 9939444940800*z^4*y^2 + 58913708451840*z^4*y + 74194590560784*z^4 + 453869568000*z^3*y^3 + 32327457177600*z^3*y^2 + 117124731187200*z^3*y
       + 109791355602432*z^3 + 9340157952000*z^2*y^3 + 71637488640000*z^2*y^2 + 171875347338240*z^2*y + 122610203639776*z^2 + 19325288448000*z*y^3 + 100685190758400*z*y^2
       + 170525516682240*z*y + 93780933625088*z + 4299816960000*y^4 + 28474343424000*y^3 + 74910326169600*y^2 + 92476875479040*y + 38253464137936) (by positivity) ?_
    unfold mnLam mn2 mn1; field_simp; ring
  have lam_low_b : 0 ≤ 4 + mnLam (1 + z) (720 / (720*y + z^5 + 11*z^4 + 64*z^3 + 256*z^2 + 719*z + 1237)) := by
    refine key (N := 16*z^20 + 704*z^19 + 18592*z^18 + 323136*z^17 + 4008528*z^16 + 46080*z^15*y + 38021184*z^15 + 1520640*z^14*y + 289250112*z^14 + 31795200*z^13*y + 1820872896*z^13
       + 409559040*z^12*y + 9685439328*z^12 + 3640688640*z^11*y + 44176912064*z^11 + 49766400*z^10*y^2 + 24427699200*z^10*y + 174654775936*z^10 + 1094860800*z^9*y^2
       + 130147476480*z^9*y + 603417960512*z^9 + 16870809600*z^8*y^2 + 564939878400*z^8*y + 1834082123616*z^8 + 131383296000*z^7*y^2 + 2037033722880*z^7*y + 4932153171648*z^7
       + 685581926400*z^6*y^2 + 6204306631680*z^6*y + 11775270078144*z^6 + 23887872000*z^5*y^3 + 2733668352000*z^5*y^2 + 16151317954560*z^5*y + 24916109726784*z^5
       + 262766592000*z^4*y^3 + 8452424908800*z^4*y^2 + 36219048099840*z^4*y + 46178261065104*z^4 + 2603778048000*z^3*y^3 + 20072978841600*z^3*y^2 + 70108484659200*z^3*y
       + 72720537405312*z^3 + 2890432512000*z^2*y^3 + 42855588864000*z^2*y^2 + 113231940387840*z^2*y + 91292928799456*z^2 + 15025471488000*z*y^3 + 76364351078400*z*y^2
       + 133655432279040*z*y + 80418989460608*z + 4299816960000*y^4 + 30624251904000*y^3 + 77391678873600*y^2 + 81965328445440*y + 36671885256016) (by positivity) ?_
    unfold mnLam mn2 mn1; field_simp; ring
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- `w / h` is at least the first terms of its series. -/
lemma share_series {w : ℝ} (hw : 0 < w) (n : ℕ) : ∑ i ∈ Finset.range n, w ^ i / (i + 1).factorial ≤ 1 / share w := by
  have a := sum_le_exp_of_nonneg hw.le (n + 1)
  rw [Finset.sum_range_succ'] at a
  norm_num at a
  rw [share, one_div_div, le_div_iff₀ hw, Finset.sum_mul]
  refine le_trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)) (by linarith : ∑ k ∈ Finset.range n, w ^ (k + 1) / ((k + 1).factorial : ℝ) ≤ exp w - 1)
  ring

lemma share_slope {w : ℝ} (hw : 0 < w) : HasDerivAt share (share w * (1 - w - share w) / w) w := by
  have e := em1_pos hw
  refine ((hasDerivAt_id w).div ((hasDerivAt_exp w).sub_const 1) e.ne').congr_deriv ?_
  simp only [id, share]; field_simp; ring

/-- All the numbers, for `h = w / (e^w - 1)`. -/
lemma min_numbers {w : ℝ} (hw : 0 < w) : -1.25 ≤ mnPsi w (share w) ∧ mnPsi w (share w) ≤ (if w ≤ 1 then 1.25 else 1.25 + 2.5 * w) ∧ |mnLam w (share w)| ≤ 4 := by
  have S := share_pos hw
  have S0 := S.ne'
  split_ifs with h1
  · have a : 1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24 ≤ 1 / share w := le_trans (le_of_eq (by norm_num [Finset.sum_range_succ, Nat.factorial])) (share_series hw 4)
    have z0 : 0 ≤ 1 / w - 1 := by rw [sub_nonneg, le_div_iff₀ hw]; linarith
    have := min_numbers_a z0 (sub_nonneg.2 a)
    have e1 : 1 / (1 + (1 / w - 1)) = w := by field_simp; ring
    have e2 : 24*((1 / w - 1) + 1)^3 / ((24*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1)^3 + 72*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1)^2 + 72*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1) + 24*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24)) + 24*(1 / w - 1)^3 + 84*(1 / w - 1)^2 + 100*(1 / w - 1) + 41)) = share w := by
      rw [show (24*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1)^3 + 72*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1)^2 + 72*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24))*(1 / w - 1) + 24*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24)) + 24*(1 / w - 1)^3 + 84*(1 / w - 1)^2 + 100*(1 / w - 1) + 41) = 24*((1 / w - 1) + 1)^3 * (1 / share w) by field_simp; ring]
      have : (1 / w - 1) + 1 ≠ 0 := by rw [sub_add_cancel]; positivity
      field_simp
    rw [e1, e2] at this
    exact ⟨this.1, this.2.1, abs_le.2 this.2.2⟩
  · push Not at h1
    have a : 1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24 + w ^ 4 / 120 + w ^ 5 / 720 ≤ 1 / share w := le_trans (le_of_eq (by norm_num [Finset.sum_range_succ, Nat.factorial])) (share_series hw 6)
    have := min_numbers_b (sub_nonneg.2 h1.le) (sub_nonneg.2 a)
    have e1 : 1 + (w - 1) = w := by ring
    have e2 : 720 / ((720*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24 + w ^ 4 / 120 + w ^ 5 / 720)) + (w - 1)^5 + 11*(w - 1)^4 + 64*(w - 1)^3 + 256*(w - 1)^2 + 719*(w - 1) + 1237)) = share w := by
      rw [show (720*(1 / share w - (1 + w / 2 + w ^ 2 / 6 + w ^ 3 / 24 + w ^ 4 / 120 + w ^ 5 / 720)) + (w - 1)^5 + 11*(w - 1)^4 + 64*(w - 1)^3 + 256*(w - 1)^2 + 719*(w - 1) + 1237) = 720 * (1 / share w) by field_simp; ring]
      field_simp
    rw [e1, e2] at this
    exact ⟨this.1, this.2.1, abs_le.2 this.2.2⟩

/-- **Lemma 6** of regressions.rst, the fourth derivatives for the smallest extreme value under the odds: at every `v`, `ψ''''` is at most 1.25 in size below 0 and `1.25 + 2.5 e^v` above, and `λ''''` at most 4. -/
theorem fourth_odds_min : FourthBelow (oddsCurve minLaw).ψ' (fun v => if v ≤ 0 then 1.25 else 1.25 + 2.5 * exp |v|) ∧ FourthBelow (lamOdds minLaw) (fun _ => 4) := by
  have L : lamOdds minLaw = fun v => 1 - share (exp v) := funext fun v => (min_forms v).2
  have P : (oddsCurve minLaw).ψ' = fun v => exp v + share (exp v) := funext fun v => (min_forms v).1
  have dw := hasDerivAt_exp
  have dh : ∀ v, HasDerivAt (fun v => share (exp v)) (mn1 (exp v) (share (exp v))) v := fun v =>
    ((share_slope (exp_pos v)).comp v (dw v)).congr_deriv (by unfold mn1; have := exp_pos v; field_simp)
  have dk : ∀ v, HasDerivAt (fun v => 1 - exp v - share (exp v)) (-exp v - mn1 (exp v) (share (exp v))) v := fun v => ((dw v).const_sub 1).sub (dh v)
  have dh1 : ∀ v, HasDerivAt (fun v => mn1 (exp v) (share (exp v))) (mn2 (exp v) (share (exp v))) v := fun v =>
    ((dh v).mul (dk v)).congr_deriv (by unfold mn2; ring)
  have dh2 : ∀ v, HasDerivAt (fun v => mn2 (exp v) (share (exp v))) (-mnLam (exp v) (share (exp v))) v := fun v =>
    (((dh1 v).mul (dk v)).add ((dh v).mul ((dw v).neg.sub (dh1 v)))).congr_deriv (by unfold mnLam; simp only [Pi.sub_apply, Pi.neg_apply]; ring)
  have c : Chain (lamOdds minLaw) (fun v => -mn1 (exp v) (share (exp v))) (fun v => -mn2 (exp v) (share (exp v))) (fun v => mnLam (exp v) (share (exp v))) :=
    ⟨fun v => by rw [L]; exact (dh v).const_sub 1, fun v => (dh1 v).neg, fun v => (dh2 v).neg.congr_deriv (neg_neg _)⟩
  refine ⟨⟨_, _, _, psi_chain (slope_of_log (oddsCurve minLaw).pos (lamOdds_slope minLaw)) c, fun v => ?_⟩, _, _, _, c, fun v => (min_numbers (exp_pos v)).2.2⟩
  obtain ⟨b1, b2, -⟩ := min_numbers (exp_pos v)
  have e : (oddsCurve minLaw).ψ' v * (lamOdds minLaw v ^ 3 + 3 * lamOdds minLaw v * -mn1 (exp v) (share (exp v)) + -mn2 (exp v) (share (exp v))) = mnPsi (exp v) (share (exp v)) := by rw [P, L]; rfl
  show |_| ≤ (if v ≤ 0 then (1.25 : ℝ) else 1.25 + 2.5 * exp |v|)
  rw [e, abs_le]
  have x := exp_pos v
  by_cases hv : v ≤ 0
  · rw [ite_eq_left (exp_le_one_iff.2 hv)] at b2
    rw [ite_eq_left hv]; exact ⟨by linarith, b2⟩
  · rw [ite_eq_right (fun h => hv (exp_le_one_iff.1 h))] at b2
    rw [ite_eq_right hv, abs_of_pos (not_le.1 hv)]; exact ⟨by linarith, b2⟩

/-- **Lemma 6** of regressions.rst, the fourth derivatives for the largest extreme value under the odds, the mirror image. -/
theorem fourth_odds_max : FourthBelow (oddsCurve maxLaw).ψ' (fun v => if v < 0 then 1.25 + 2.5 * exp |v| else 1.25) ∧ FourthBelow (lamOdds maxLaw) (fun _ => 4) := by
  obtain ⟨a, b⟩ := fourth_odds_min
  have e1 : (oddsCurve maxLaw).ψ' = fun v => (oddsCurve minLaw).ψ' (-v) := funext fun v => (max_mirror v).2
  have e2 : lamOdds maxLaw = fun v => -lamOdds minLaw (-v) := funext max_lam
  rw [e1, e2]
  refine ⟨?_, b.mirror.neg⟩
  convert a.mirror using 2 with v
  rw [abs_neg]; by_cases h : v < 0
  · rw [ite_eq_left h, ite_eq_right (by linarith)]
  · rw [ite_eq_right h, ite_eq_left (by linarith)]

end Surpyval.RegressionsFourthMin

#print axioms Surpyval.RegressionsFourthMin.fourth_odds_min
#print axioms Surpyval.RegressionsFourthMin.fourth_odds_max
