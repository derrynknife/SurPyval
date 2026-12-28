"""Cases: name, method, args, alpha, side. Levels and sides rotate; fixed before any result."""

L = [
    (0.2, "two-sided"),
    (0.05, "two-sided"),
    (0.01, "two-sided"),
    (0.05, "lower"),
    (0.05, "upper"),
    (0.2, "lower"),
    (0.01, "upper"),
]
R = [  # model, method, positional args
    ("CrowAMSAA", "param_cb", ("alpha",)),
    ("CrowAMSAA", "param_cb", ("beta",)),
    ("CrowAMSAA", "next_failure_mean_cb", (60.0,)),
    ("GoelOkumoto", "param_cb", ("a",)),
    ("GoelOkumoto", "param_cb", ("b",)),
    ("GoelOkumoto", "remaining_faults_cb", ([60.0],)),
    ("JelinskiMoranda", "param_cb", ("N",)),
    ("JelinskiMoranda", "param_cb", ("phi",)),
    ("LittlewoodVerrall", "param_cb", ("alpha",)),
    ("LittlewoodVerrall", "param_cb", ("beta1",)),
    ("LittlewoodVerrall", "next_failure_sf_cb", ([5.0],)),
    ("LittlewoodVerrall", "next_failure_mean_cb", ()),
    ("ProportionalIntensityNHPP", "param_cb", ("b",)),
    ("ProportionalIntensityNHPP", "param_cb", ("coef_0",)),
    ("ProportionalIntensityNHPP", "cif_cb", ([30.0], [0.5])),
    ("ProportionalIntensityRenewal", "param_cb", ("q",)),
    ("ProportionalIntensityRenewal", "param_cb", ("coef_0",)),
    ("ProportionalIntensityRenewal[kijima ii]", "param_cb", ("alpha",)),
    ("ProportionalIntensityRenewal[kijima ii]", "param_cb", ("q",)),
    ("ProportionalIntensityARA", "param_cb", ("beta",)),
    ("GeneralizedRenewal", "param_cb", ("q",)),
    ("GeneralizedRenewal", "param_cb", ("alpha",)),
    ("GeneralizedRenewal", "next_failure_sf_cb", ([5.0],)),
    ("GeneralizedRenewal[kijima ii]", "param_cb", ("beta",)),
    ("GeneralizedOneRenewal", "param_cb", ("q",)),
    ("GeneralizedOneRenewal", "next_failure_qf_cb", ([0.5],)),
    ("ARA", "param_cb", ("rho",)),
    ("ARI", "param_cb", ("rho",)),
    ("ARI", "param_cb", ("beta",)),
    ("CauseSpecificNHPP", "total_cif_cb", ([30.0],)),
    ("CauseSpecificFrailty", "param_cb", ("theta",)),
    ("CauseSpecificFrailty", "param_cb", ("a: b",)),
    ("CauseSpecificFrailty", "correlation_cb", (25.0, [0.5], "a", "b")),
    ("JointFrailty", "param_cb", ("theta",)),
    ("JointFrailty", "param_cb", ("alpha",)),
    ("JointFrailty", "param_cb", ("recurrent: coef_0",)),
    ("JointFrailty", "sf_cb", ([20.0], [0.5])),
    ("CrowAMSAA[frailty=gamma]", "param_cb", ("theta",)),
    ("CrowAMSAA[frailty=gamma]", "cif_cb", ([30.0],)),
    ("Duane[frailty=lognormal]", "param_cb", ("theta",)),
    ("Duane[frailty=lognormal]", "param_cb", ("alpha",)),
    ("ProportionalIntensityNHPP[frailty=gamma]", "param_cb", ("coef_0",)),
    ("ProportionalIntensityNHPP[frailty=lognormal]", "param_cb", ("theta",)),
    ("CrowAMSAA[frailty=gamma,nested]", "param_cb", ("theta_cluster",)),
    ("CrowAMSAA[frailty=gamma,nested]", "param_cb", ("beta",)),
    (
        "ProportionalIntensityNHPP[frailty=gamma,nested]",
        "param_cb",
        ("theta_item",),
    ),
    ("RecurrentCoxFrailty", "param_cb", ("theta",)),
    ("RecurrentCoxFrailty[lognormal]", "param_cb", ("coef_0",)),
    ("DegradationAnalysis[linear]", "induced_cb", ([900.0],)),
    ("DegradationAnalysis[linear]", "induced_cb", ([1300.0],)),
    ("DegradationAnalysis[spline]", "induced_cb", ([900.0],)),
    ("WienerProcess", "param_cb", ("sigma",)),
    ("WienerProcess", "mean_cb", ()),
    ("GammaProcess", "param_cb", ("alpha",)),
    ("GammaProcess", "quantile_cb", ([0.1],)),
    ("GammaProcess", "cb", ([180.0],)),
    ("DestructiveDegradation", "param_cb", ("sigma",)),
    ("DestructiveDegradation", "param_cb", ("beta1",)),
    ("DestructiveDegradation", "cb", ([60.0],)),
    ("DestructiveDegradation", "quantile_cb", ([0.1],)),
    ("DestructiveDegradation", "mean_cb", ()),
]
JOINT = [
    ("WeibullJointPH", "param_cb", ("marker_effect",)),
    ("WeibullJointPH", "param_cb", ("sd_b",)),
    ("WeibullJointPH", "cb", ([200.0], [0.5])),
    ("WeibullJointAFT", "param_cb", ("beta",)),
]
CASES = [(i,) + c + L[i % len(L)] for i, c in enumerate(R)]
CASES += [(100 + i,) + c + L[(1, 4, 1, 3)[i]] for i, c in enumerate(JOINT)]
from hard import H

CASES += [
    (61 + i, "*" + c[0])
    + c[1:]
    + ((0.05, "two-sided") if i < 6 else L[i % len(L)])
    for i, c in enumerate(H)
]
