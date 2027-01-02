"""Plain English anatomical names for all 116 SPM12 AAL regions."""

_BASE_NAMES: dict[str, str] = {
    "Precentral": "precentral gyrus",
    "Frontal_Sup": "superior frontal gyrus",
    "Frontal_Sup_Orb": "orbital superior frontal gyrus",
    "Frontal_Mid": "middle frontal gyrus",
    "Frontal_Mid_Orb": "orbital middle frontal gyrus",
    "Frontal_Inf_Oper": "opercular inferior frontal gyrus",
    "Frontal_Inf_Tri": "triangular inferior frontal gyrus",
    "Frontal_Inf_Orb": "orbital inferior frontal gyrus",
    "Rolandic_Oper": "rolandic operculum",
    "Supp_Motor_Area": "supplementary motor area",
    "Olfactory": "olfactory cortex",
    "Frontal_Sup_Medial": "medial superior frontal gyrus",
    "Frontal_Med_Orb": "medial orbital frontal gyrus",
    "Rectus": "gyrus rectus",
    "Insula": "insula",
    "Cingulum_Ant": "anterior cingulate gyrus",
    "Cingulum_Mid": "middle cingulate gyrus",
    "Cingulum_Post": "posterior cingulate gyrus",
    "Hippocampus": "hippocampus",
    "ParaHippocampal": "parahippocampal gyrus",
    "Amygdala": "amygdala",
    "Calcarine": "calcarine cortex",
    "Cuneus": "cuneus",
    "Lingual": "lingual gyrus",
    "Occipital_Sup": "superior occipital gyrus",
    "Occipital_Mid": "middle occipital gyrus",
    "Occipital_Inf": "inferior occipital gyrus",
    "Fusiform": "fusiform gyrus",
    "Postcentral": "postcentral gyrus",
    "Parietal_Sup": "superior parietal gyrus",
    "Parietal_Inf": "inferior parietal gyrus",
    "SupraMarginal": "supramarginal gyrus",
    "Angular": "angular gyrus",
    "Precuneus": "precuneus",
    "Paracentral_Lobule": "paracentral lobule",
    "Caudate": "caudate nucleus",
    "Putamen": "putamen",
    "Pallidum": "globus pallidus",
    "Thalamus": "thalamus",
    "Heschl": "Heschl's gyrus",
    "Temporal_Sup": "superior temporal gyrus",
    "Temporal_Pole_Sup": "superior temporal pole",
    "Temporal_Mid": "middle temporal gyrus",
    "Temporal_Pole_Mid": "middle temporal pole",
    "Temporal_Inf": "inferior temporal gyrus",
    "Cerebelum_Crus1": "cerebellum crus 1",
    "Cerebelum_Crus2": "cerebellum crus 2",
    "Cerebelum_3": "cerebellum lobule 3",
    "Cerebelum_4_5": "cerebellum lobules 4–5",
    "Cerebelum_6": "cerebellum lobule 6",
    "Cerebelum_7b": "cerebellum lobule 7b",
    "Cerebelum_8": "cerebellum lobule 8",
    "Cerebelum_9": "cerebellum lobule 9",
    "Cerebelum_10": "cerebellum lobule 10",
}

_VERMIS_NAMES: dict[str, str] = {
    "Vermis_1_2": "Cerebellar vermis 1–2",
    "Vermis_3": "Cerebellar vermis 3",
    "Vermis_4_5": "Cerebellar vermis 4–5",
    "Vermis_6": "Cerebellar vermis 6",
    "Vermis_7": "Cerebellar vermis 7",
    "Vermis_8": "Cerebellar vermis 8",
    "Vermis_9": "Cerebellar vermis 9",
    "Vermis_10": "Cerebellar vermis 10",
}


def to_plain_name(aal_name: str) -> str:
    """Convert an AAL label such as 'Precentral_L' into 'Left precentral gyrus'."""
    if aal_name in _VERMIS_NAMES:
        return _VERMIS_NAMES[aal_name]
    if aal_name.endswith("_L"):
        base = aal_name[:-2]
        if base not in _BASE_NAMES:
            raise KeyError(f"No plain name mapping for AAL base '{base}' ({aal_name}).")
        return f"Left {_BASE_NAMES[base]}"
    if aal_name.endswith("_R"):
        base = aal_name[:-2]
        if base not in _BASE_NAMES:
            raise KeyError(f"No plain name mapping for AAL base '{base}' ({aal_name}).")
        return f"Right {_BASE_NAMES[base]}"
    raise KeyError(f"No plain name mapping for AAL region '{aal_name}'.")
