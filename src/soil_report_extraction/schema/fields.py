"""The field list: parameters we extract, their canonical units and bounds.

Core fields gate a release; anything not listed is `Parameter.OTHER`. Descriptions go into the
prompt, so they are English only. Bounds are in the canonical unit: outside `physical_bounds` is
an error, outside `plausible_range` a warning.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

INF = math.inf


class Tier(StrEnum):
    """Core fields gate a release; extended ones are scored when present."""

    CORE = "core"
    EXTENDED = "extended"


class Parameter(StrEnum):
    # core
    PH = "ph"
    ORGANIC_MATTER = "organic_matter"
    ORGANIC_CARBON = "organic_carbon"
    TOTAL_NITROGEN = "total_nitrogen"
    P_AVAILABLE = "p_available"
    K_EXCHANGEABLE = "k_exchangeable"
    CA_EXCHANGEABLE = "ca_exchangeable"
    MG_EXCHANGEABLE = "mg_exchangeable"
    NA_EXCHANGEABLE = "na_exchangeable"
    CEC = "cec"
    EC = "ec"
    CARBONATE_TOTAL = "carbonate_total"
    SAND = "sand"
    SILT = "silt"
    CLAY = "clay"
    FE_AVAILABLE = "fe_available"
    MN_AVAILABLE = "mn_available"
    ZN_AVAILABLE = "zn_available"
    CU_AVAILABLE = "cu_available"
    B_AVAILABLE = "b_available"
    # extended: lime and ratios
    CARBONATE_ACTIVE = "carbonate_active"
    C_N_RATIO = "c_n_ratio"
    MG_K_RATIO = "mg_k_ratio"
    C_S_RATIO = "c_s_ratio"
    # extended: base saturation
    BASE_SATURATION = "base_saturation"
    CA_SATURATION = "ca_saturation"
    MG_SATURATION = "mg_saturation"
    K_SATURATION = "k_saturation"
    NA_SATURATION = "na_saturation"
    H_SATURATION = "h_saturation"
    AL_SATURATION = "al_saturation"
    # extended: other nutrients
    S_AVAILABLE = "s_available"
    MO_AVAILABLE = "mo_available"
    CO_AVAILABLE = "co_available"
    SE_AVAILABLE = "se_available"
    SI_AVAILABLE = "si_available"
    INORGANIC_CARBON = "inorganic_carbon"
    # extended: soil stocks (area based)
    N_STOCK = "n_stock"
    S_STOCK = "s_stock"
    P_STOCK = "p_stock"
    K_STOCK = "k_stock"
    CA_STOCK = "ca_stock"
    MG_STOCK = "mg_stock"
    # extended: physical
    BULK_DENSITY = "bulk_density"
    FIELD_CAPACITY = "field_capacity"
    WILTING_POINT = "wilting_point"
    AVAILABLE_WATER = "available_water"
    # extended: biology
    MICROBIAL_BIOMASS = "microbial_biomass"
    MICROBIAL_ACTIVITY = "microbial_activity"
    FUNGAL_BIOMASS = "fungal_biomass"
    BACTERIAL_BIOMASS = "bacterial_biomass"
    # anything not in the list above
    OTHER = "other"


@dataclass(frozen=True)
class FieldSpec:
    """One parameter: tier, canonical unit (None: kept as printed), prompt text and bounds."""

    key: Parameter
    tier: Tier
    canonical_unit: str | None
    description: str
    physical_bounds: tuple[float, float] | None = None
    plausible_range: tuple[float, float] | None = None


_P = Parameter
_C, _E = Tier.CORE, Tier.EXTENDED
_NON_NEGATIVE = (0.0, INF)
_PERCENT = (0.0, 100.0)


def _available(key: Parameter, element: str, plausible: tuple[float, float] | None) -> FieldSpec:
    return FieldSpec(
        key,
        _C if plausible is not None else _E,
        "mg/kg",
        f"Plant-available {element} concentration (any extraction method)",
        _NON_NEGATIVE,
        plausible,
    )


def _saturation(key: Parameter, what: str) -> FieldSpec:
    # Can exceed 100 % in calcareous soils, so 100 is only a plausibility limit.
    return FieldSpec(key, _E, "%", f"{what} saturation of the CEC", _NON_NEGATIVE, _PERCENT)


def _stock(key: Parameter, element: str) -> FieldSpec:
    return FieldSpec(
        key,
        _E,
        "kg/ha",
        f"Total {element} stock of the sampled layer, area based",
        _NON_NEGATIVE,
    )


def _biology(key: Parameter, what: str) -> FieldSpec:
    return FieldSpec(key, _E, None, what, _NON_NEGATIVE)


_SPECS: tuple[FieldSpec, ...] = (
    # core: chemistry
    FieldSpec(
        _P.PH,
        _C,
        "pH",
        "Soil pH; the medium (water, CaCl2, KCl) goes in method",
        (0.0, 14.0),
        (3.5, 10.0),
    ),
    FieldSpec(
        _P.ORGANIC_MATTER,
        _C,
        "%",
        "Soil organic matter (not organic carbon)",
        _PERCENT,
        (0.1, 20.0),
    ),
    FieldSpec(
        _P.ORGANIC_CARBON,
        _C,
        "%",
        "Soil organic carbon (not organic matter)",
        _PERCENT,
        (0.05, 12.0),
    ),
    FieldSpec(
        _P.TOTAL_NITROGEN,
        _C,
        "g/kg",
        "Total nitrogen concentration (not an area-based stock)",
        (0.0, 1000.0),
        (0.1, 20.0),
    ),
    FieldSpec(
        _P.P_AVAILABLE,
        _C,
        "mg/kg",
        "Plant-available phosphorus (Olsen, Mehlich-3, Bray, CaCl2, ...)",
        _NON_NEGATIVE,
        (0.5, 500.0),
    ),
    FieldSpec(
        _P.K_EXCHANGEABLE,
        _C,
        "mg/kg",
        "Exchangeable or plant-available potassium",
        _NON_NEGATIVE,
        (10.0, 3000.0),
    ),
    FieldSpec(
        _P.CA_EXCHANGEABLE,
        _C,
        "mg/kg",
        "Exchangeable or plant-available calcium",
        _NON_NEGATIVE,
        (20.0, 15000.0),
    ),
    FieldSpec(
        _P.MG_EXCHANGEABLE,
        _C,
        "mg/kg",
        "Exchangeable or plant-available magnesium",
        _NON_NEGATIVE,
        (5.0, 3000.0),
    ),
    FieldSpec(
        _P.NA_EXCHANGEABLE,
        _C,
        "mg/kg",
        "Exchangeable or plant-available sodium",
        _NON_NEGATIVE,
        (0.0, 5000.0),
    ),
    FieldSpec(
        _P.CEC,
        _C,
        "cmol(+)/kg",
        "Cation exchange capacity",
        _NON_NEGATIVE,
        (1.0, 100.0),
    ),
    FieldSpec(
        _P.EC,
        _C,
        "dS/m",
        "Electrical conductivity / salinity; the extraction ratio goes in method",
        _NON_NEGATIVE,
        (0.0, 20.0),
    ),
    FieldSpec(
        _P.CARBONATE_TOTAL,
        _C,
        "%",
        "Total lime / total carbonates as CaCO3",
        _PERCENT,
        (0.0, 80.0),
    ),
    # core: texture
    FieldSpec(_P.SAND, _C, "%", "Sand fraction", _PERCENT),
    FieldSpec(_P.SILT, _C, "%", "Silt fraction", _PERCENT),
    FieldSpec(_P.CLAY, _C, "%", "Clay fraction", _PERCENT),
    # core: micronutrients
    _available(_P.FE_AVAILABLE, "iron", (0.5, 500.0)),
    _available(_P.MN_AVAILABLE, "manganese", (0.5, 500.0)),
    _available(_P.ZN_AVAILABLE, "zinc", (0.1, 100.0)),
    _available(_P.CU_AVAILABLE, "copper", (0.1, 100.0)),
    _available(_P.B_AVAILABLE, "boron", (0.05, 10.0)),
    # extended: lime and ratios
    FieldSpec(
        _P.CARBONATE_ACTIVE,
        _E,
        "%",
        "Active lime as CaCO3",
        _PERCENT,
        (0.0, 30.0),
    ),
    FieldSpec(
        _P.C_N_RATIO,
        _E,
        None,
        "Carbon to nitrogen ratio",
        _NON_NEGATIVE,
        (3.0, 50.0),
    ),
    FieldSpec(_P.MG_K_RATIO, _E, None, "Magnesium to potassium ratio", _NON_NEGATIVE),
    FieldSpec(_P.C_S_RATIO, _E, None, "Carbon to sulphur ratio", _NON_NEGATIVE),
    # extended: base saturation
    _saturation(_P.BASE_SATURATION, "Total base"),
    _saturation(_P.CA_SATURATION, "Calcium"),
    _saturation(_P.MG_SATURATION, "Magnesium"),
    _saturation(_P.K_SATURATION, "Potassium"),
    _saturation(_P.NA_SATURATION, "Sodium"),
    _saturation(_P.H_SATURATION, "Hydrogen"),
    _saturation(_P.AL_SATURATION, "Aluminium"),
    # extended: other nutrients
    _available(_P.S_AVAILABLE, "sulphur", None),
    _available(_P.MO_AVAILABLE, "molybdenum", None),
    _available(_P.CO_AVAILABLE, "cobalt", None),
    _available(_P.SE_AVAILABLE, "selenium", None),
    _available(_P.SI_AVAILABLE, "silicon", None),
    FieldSpec(
        _P.INORGANIC_CARBON,
        _E,
        "%",
        "Inorganic (carbonate) carbon",
        _PERCENT,
    ),
    # extended: stocks
    _stock(_P.N_STOCK, "nitrogen"),
    _stock(_P.S_STOCK, "sulphur"),
    _stock(_P.P_STOCK, "phosphorus"),
    _stock(_P.K_STOCK, "potassium"),
    _stock(_P.CA_STOCK, "calcium"),
    _stock(_P.MG_STOCK, "magnesium"),
    # extended: physical (units vary between labs, kept as printed)
    FieldSpec(
        _P.BULK_DENSITY,
        _E,
        "g/cm3",
        "Dry bulk density",
        (0.0, 3.0),
        (0.1, 2.0),
    ),
    FieldSpec(_P.FIELD_CAPACITY, _E, None, "Water content at field capacity"),
    FieldSpec(_P.WILTING_POINT, _E, None, "Water content at wilting point"),
    FieldSpec(_P.AVAILABLE_WATER, _E, None, "Plant-available water capacity"),
    # extended: biology
    _biology(_P.MICROBIAL_BIOMASS, "Microbial biomass"),
    _biology(_P.MICROBIAL_ACTIVITY, "Microbial activity / soil respiration"),
    _biology(_P.FUNGAL_BIOMASS, "Fungal biomass"),
    _biology(_P.BACTERIAL_BIOMASS, "Bacterial biomass"),
)

FIELDS: Mapping[Parameter, FieldSpec] = MappingProxyType({spec.key: spec for spec in _SPECS})
