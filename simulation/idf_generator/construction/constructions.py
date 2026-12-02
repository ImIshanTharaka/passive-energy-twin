"""
constructions.py - Material and construction (assembly) specifications.

This module translates the sampled envelope parameters into a set of
EnergyPlus Material objects and Construction (assembly) objects. It is
independent of EnergyPlus / eppy: it produces pure data structures
(dataclasses) that generator.py later translates into IDF objects.

STUDY 2 (generator v2, Dec 2026) - air-conditioned offices in Sri Lanka.
Plan: claude/Phase2T.2_Execution_Plan.md, items (a), (b), (g).

PARAMETERS HANDLED
------------------
  wall_u_value            W/m^2.K   assembly U of the exterior wall,
                                     INCLUDING standard surface films
  roof_u_value            W/m^2.K   assembly U of the roof, incl. films
  wall_thermal_mass       kJ/m^2.K  heat capacity of the wall's MASS LAYER
                                     only (plasters add ~42 kJ/m^2.K)
  wall_solar_absorptance  0-1       outer wall finish (white ~0.2, dark ~0.9)
  roof_solar_absorptance  0-1       outer roof finish (cool roof <= 0.45 under
                                     EEBC 2021 s5.3.3: reflectance >= 0.55)

  The ground slab is FIXED (uninsulated F-factor; item g): slab insulation
  is not a tropical design strategy, so floor_r_value is no longer an input.

U-VALUE CONVENTION (changed from Study 1)
-----------------------------------------
Study 1 sampled R of the layers only (films excluded). Study 2 samples the
assembly U-value INCLUDING the standard surface films, because that is how
EEBC 2021 (Tables 5.4-1..3, Appendix 4) and designers state U, and because
the design space samples uniformly in U (decision T-D3). Conversion:

    R_layers = 1 / U  -  R_films

Standard films: ASHRAE 90.1-2019 Normative Appendix A (A9.4.1):
    exterior surface (all)            R-0.17 IP = 0.030 m^2.K/W
    interior surface, vertical wall   R-0.68 IP = 0.120 m^2.K/W
    interior surface, roof (heat up)  R-0.61 IP = 0.107 m^2.K/W
The films are a CONVERSION convention only. During simulation EnergyPlus
computes the convection and radiation at each surface every timestep.

HIGH-U HEAVY WALLS (item b, decision 2T2-D1)
--------------------------------------------
Study 1 set the concrete thickness from the target mass and then ADDED
insulation to reach the target R. It refused any target R below the fixed
layers. A typical Sri Lankan wall (200 mm brick or block, plastered, no
insulation, U ~ 2.5-3.4) was therefore impossible when the mass was high.

Study 2 rule, for each opaque assembly with a mass layer:
  1. Mass-layer thickness from the target heat capacity (walls) or fixed
     (roof slab). Density and specific heat stay fixed, so the MASS IS
     ALWAYS EXACT.
  2. Insulation R needed = R_layers - R_other(at the nominal conductivity).
     If it is >= MIN_INSULATION_R: add an insulation layer (Study 1 path).
  3. Otherwise there is NO insulation layer and the conductivity of the
     mass layer is SOLVED so the layers reach R_layers exactly:
         k = thickness / (R_layers - R_plasters)
     This represents the family of dense masonry/concrete products of that
     weight (k from ~0.9 for brick-like to MASS_K_MAX for reinforced
     concrete). If k would exceed MASS_K_MAX the (U, mass) pair is not
     buildable and a ValueError names the largest feasible U
     (max_wall_u_value / max_roof_u_value).
So U and mass stay independent inputs and both are reproduced exactly.
At the switch the last MIN_INSULATION_R of insulation moves into the mass
layer (k steps down ~11 %); total R, U and mass are unchanged, so the
thermal effect is negligible.

ASSEMBLIES PRODUCED (outside -> inside)
---------------------------------------
  ExteriorWall:
      ExteriorPlaster(abs) | [WallInsulation] | WallMassLayer | InteriorPlaster
      Plastered masonry/concrete wall, external insulation when needed.

  Roof:
      RoofScreed(abs) | [RoofInsulation] | RoofSlab (125 mm RC) | CeilingPlaster
      Flat reinforced-concrete roof slab, the common Sri Lankan office roof.
      Roof mass is fixed (not an input).

  Ground floor: F-FACTOR slab-on-grade, FIXED uninsulated (item g)
      As in Study 1 (Decision G1), each ground-floor zone gets a
      Construction:FfactorGroundFloor with outside boundary condition
      GroundFCfactorMethod; ground temperatures come from the EPW header.
      F = 0.73 Btu/h.ft.F (uninsulated, ASHRAE 90.1-2019 Table A6.3.1).

  InteriorWall (symmetric):            Gypsum | SoundInsulation | Gypsum
  InteriorCeilingFloor (floor side):   AcousticTile | ConcreteDeck | Carpet
  InteriorCeilingFloorReversed:        Carpet | ConcreteDeck | AcousticTile
      Interzone surfaces: EnergyPlus does NOT reverse layers automatically,
      so the asymmetric slab needs a mirrored twin (unchanged from Study 1).

MATERIAL PROPERTIES
-------------------
Cement-sand plaster/screed: CIBSE Guide A Table 3.39 (k 0.72, 1860 kg/m^3,
840 J/kg.K). Wall mass layer: Study 1 dense concrete density and specific
heat (2240 kg/m^3, 836 J/kg.K) so the mass definition is unchanged.
Reinforced concrete roof slab: ISO 10456:2007 Table 3, 1 % steel (k 2.3,
2300 kg/m^3, 1000 J/kg.K). Insulation: generic k 0.040. Interior
partition and floor materials: ASHRAE Fundamentals Ch. 26 / EnergyPlus
data library (unchanged from Study 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


# ---------- Type aliases ----------

Roughness = Literal[
    "VeryRough", "Rough", "MediumRough",
    "MediumSmooth", "Smooth", "VerySmooth",
]

BuildMode = Literal["insulated", "solved_conductivity"]


# ---------- Data classes ----------

@dataclass(frozen=True)
class MaterialSpec:
    """
    EnergyPlus 'Material' object specification (opaque solid layer).

    Properties
    ----------
    name : unique IDF object name
    roughness : one of EnergyPlus's 6 roughness categories (affects film
                coefficient calculation for exterior surfaces)
    thickness : m
    conductivity : W/m.K
    density : kg/m^3
    specific_heat : J/kg.K
    thermal_absorptance, solar_absorptance, visible_absorptance :
        long-wave, short-wave, and visible absorptance (0-1).
        Defaults represent typical interior/painted finishes.
    """
    name: str
    roughness: Roughness
    thickness: float
    conductivity: float
    density: float
    specific_heat: float
    thermal_absorptance: float = 0.9
    solar_absorptance: float = 0.7
    visible_absorptance: float = 0.7

    @property
    def r_value(self) -> float:
        """Layer thermal resistance, m^2.K/W."""
        return self.thickness / self.conductivity

    @property
    def heat_capacity(self) -> float:
        """Effective heat capacity per unit area, kJ/m^2.K."""
        return self.thickness * self.density * self.specific_heat / 1000.0


@dataclass(frozen=True)
class ConstructionSpec:
    """
    EnergyPlus 'Construction' object specification.

    Layers are listed outside to inside. For interzone surfaces, the
    layer order is interpreted from the perspective of the surface that
    owns the construction; the matched surface sees layers reversed.
    """
    name: str
    layers: tuple[str, ...]  # material names, outside -> inside


@dataclass(frozen=True)
class ConstructionSet:
    """
    Complete set of materials and constructions for one simulation.

    Named string fields point to the construction names that should be
    applied to surfaces of each type. generator.py uses
    get_construction_for_surface() to make the assignment.
    """
    materials: tuple[MaterialSpec, ...]
    constructions: tuple[ConstructionSpec, ...]

    # Named references for surface assignment
    exterior_wall: str
    interior_wall: str
    roof: str
    interior_ceiling_floor: str     # floor surfaces (bc=Surface)
    interior_ceiling: str           # ceiling surfaces (bc=Surface): mirror of the above
    ground_floor_ffactor: float     # W/m.K; per-zone constructions: ground_floor_construction_name()

    # How each variable assembly was built (diagnostic, reported per run)
    wall_build_mode: BuildMode = "insulated"
    roof_build_mode: BuildMode = "insulated"

    def material_by_name(self, name: str) -> MaterialSpec:
        for m in self.materials:
            if m.name == name:
                return m
        raise KeyError(f"Material {name!r} not in ConstructionSet")

    def construction_by_name(self, name: str) -> ConstructionSpec:
        for c in self.constructions:
            if c.name == name:
                return c
        raise KeyError(f"Construction {name!r} not in ConstructionSet")

    def total_r_value(self, construction_name: str) -> float:
        """Sum of layer R-values (films excluded) for the given construction."""
        c = self.construction_by_name(construction_name)
        return sum(self.material_by_name(m).r_value for m in c.layers)

    def total_heat_capacity(self, construction_name: str) -> float:
        """Sum of layer heat capacities (kJ/m^2.K) for the construction."""
        c = self.construction_by_name(construction_name)
        return sum(self.material_by_name(m).heat_capacity for m in c.layers)

    def assembly_u_value(self, construction_name: str) -> float:
        """Assembly U (W/m^2.K) incl. the standard films; exterior wall and roof only."""
        films = {self.exterior_wall: FILM_R_WALL, self.roof: FILM_R_ROOF}
        if construction_name not in films:
            raise KeyError(f"assembly U defined for the exterior wall and roof only, "
                           f"not {construction_name!r}")
        return 1.0 / (films[construction_name] + self.total_r_value(construction_name))


# ---------- Surface films (U <-> R conversion only) ----------
# ASHRAE 90.1-2019 Normative Appendix A, A9.4.1 (IP values converted).

R_SI_TO_IP = 5.678263          # m2.K/W -> h.ft2.F/Btu
FILM_R_EXTERIOR = 0.17 / R_SI_TO_IP          # 0.030 m2.K/W
FILM_R_INTERIOR_WALL = 0.68 / R_SI_TO_IP     # 0.120
FILM_R_INTERIOR_ROOF = 0.61 / R_SI_TO_IP     # 0.107 (horizontal, heat flow up)
FILM_R_WALL = FILM_R_EXTERIOR + FILM_R_INTERIOR_WALL    # 0.150
FILM_R_ROOF = FILM_R_EXTERIOR + FILM_R_INTERIOR_ROOF    # 0.137


# ---------- Fixed material constants ----------

PLASTER_K = 0.72                # W/m.K  cement-sand render (CIBSE Guide A)
PLASTER_DENSITY = 1860.0        # kg/m^3
PLASTER_CP = 840.0              # J/kg.K
EXTERIOR_PLASTER_THICKNESS = 0.015
INTERIOR_PLASTER_THICKNESS = 0.012
ROOF_SCREED_THICKNESS = 0.025

INTERIOR_PLASTER = MaterialSpec(
    name="InteriorPlaster",
    roughness="Smooth",
    thickness=INTERIOR_PLASTER_THICKNESS,
    conductivity=PLASTER_K,
    density=PLASTER_DENSITY,
    specific_heat=PLASTER_CP,
)

INTERIOR_GYPSUM = MaterialSpec(
    name="InteriorGypsum",
    roughness="MediumSmooth",
    thickness=0.013,            # 1/2 inch
    conductivity=0.16,
    density=800.0,
    specific_heat=1090.0,
)

STRUCTURAL_CONCRETE_DECK = MaterialSpec(
    name="StructuralConcreteDeck",
    roughness="MediumRough",
    thickness=0.100,            # 10 cm structural deck (intermediate floors)
    conductivity=1.31,
    density=2240.0,
    specific_heat=836.0,
)

ACOUSTIC_TILE = MaterialSpec(
    name="AcousticTile",
    roughness="MediumSmooth",
    thickness=0.020,
    conductivity=0.06,
    density=368.0,
    specific_heat=590.0,
)

CARPET = MaterialSpec(
    name="Carpet",
    roughness="VeryRough",
    thickness=0.010,
    conductivity=0.06,
    density=288.0,
    specific_heat=1380.0,
)

INTERIOR_SOUND_INSULATION = MaterialSpec(
    name="InteriorSoundInsulation",
    roughness="MediumRough",
    thickness=0.092,            # fits standard 4-inch (92 mm) stud cavity
    conductivity=0.045,
    density=30.0,
    specific_heat=1000.0,
)

# Variable-thickness insulation: only thickness changes.
INSULATION_K = 0.040            # W/m.K - generic fibrous/board insulation
INSULATION_DENSITY = 30.0       # kg/m^3
INSULATION_CP = 1000.0          # J/kg.K

# Wall mass layer: density and cp fixed (mass definition as in Study 1);
# conductivity nominal unless solved (see module docstring).
WALL_MASS_K_NOMINAL = 1.31
WALL_MASS_DENSITY = 2240.0
WALL_MASS_CP = 836.0
MIN_MASS_THICKNESS = 0.005      # 5 mm stability floor

# Roof slab: 125 mm reinforced concrete (ISO 10456, 1 % steel).
ROOF_SLAB_THICKNESS = 0.125
ROOF_SLAB_K_NOMINAL = 2.3
ROOF_SLAB_DENSITY = 2300.0
ROOF_SLAB_CP = 1000.0

# Largest conductivity a dense mass layer may be given when solved
# (ISO 10456: reinforced concrete with 2 % steel, 2.5 W/m.K).
MASS_K_MAX = 2.5

# Below this insulation R (m2.K/W; 0.4 mm of k=0.040) no insulation layer is
# written and the mass-layer conductivity is solved instead.
MIN_INSULATION_R = 0.01

# Physical bounds checked here (design ranges live in config).
ABSORPTANCE_MIN = 0.05
ABSORPTANCE_MAX = 0.98


# ---------- Slab-on-grade F-factor (fixed, item g) ----------
# ASHRAE 90.1-2019 Normative Appendix A, Table A6.3.1, unheated slab,
# uninsulated: F-0.73 Btu/h.ft.F (also the IECC/ICC slab tables).
F_IP_TO_SI = 1.730735          # Btu/h.ft.F -> W/m.K
GROUND_FLOOR_FFACTOR_IP = 0.73
GROUND_FLOOR_FFACTOR = GROUND_FLOOR_FFACTOR_IP * F_IP_TO_SI   # 1.263 W/m.K

GROUND_FLOOR_PREFIX = "GroundFloor"


def ground_floor_construction_name(zone_name: str) -> str:
    """One F-factor construction per ground-floor zone (area/perimeter differ)."""
    return f"{GROUND_FLOOR_PREFIX}_{zone_name}"


# ---------- Feasibility (used by tests and the Phase 1T range check) ----------

def wall_mass_thickness(wall_thermal_mass: float) -> float:
    """Mass-layer thickness (m) for a heat capacity in kJ/m^2.K."""
    t = wall_thermal_mass * 1000.0 / (WALL_MASS_DENSITY * WALL_MASS_CP)
    return max(t, MIN_MASS_THICKNESS)


def max_wall_u_value(wall_thermal_mass: float) -> float:
    """Largest buildable wall U (incl. films) for this mass: no insulation,
    mass layer at MASS_K_MAX."""
    r = (FILM_R_WALL + EXTERIOR_PLASTER_THICKNESS / PLASTER_K
         + INTERIOR_PLASTER_THICKNESS / PLASTER_K
         + wall_mass_thickness(wall_thermal_mass) / MASS_K_MAX)
    return 1.0 / r


def max_roof_u_value() -> float:
    """Largest buildable roof U (incl. films): no insulation, slab at MASS_K_MAX."""
    r = (FILM_R_ROOF + ROOF_SCREED_THICKNESS / PLASTER_K
         + INTERIOR_PLASTER_THICKNESS / PLASTER_K
         + ROOF_SLAB_THICKNESS / MASS_K_MAX)
    return 1.0 / r


# ---------- Top-level API ----------

def build_constructions(
    wall_u_value: float,
    roof_u_value: float,
    wall_thermal_mass: float,
    wall_solar_absorptance: float,
    roof_solar_absorptance: float,
) -> ConstructionSet:
    """
    Build the complete material + construction set from the five envelope
    parameters.

    Parameters
    ----------
    wall_u_value, roof_u_value : assembly U-values incl. standard films (W/m^2.K).
    wall_thermal_mass : heat capacity of the wall's mass layer only (kJ/m^2.K).
    wall_solar_absorptance, roof_solar_absorptance : outer-finish solar
        absorptance (0-1); visible absorptance is set equal.

    Raises
    ------
    ValueError for non-physical inputs, or a (U, mass) pair that cannot be
    built (message gives the largest feasible U).
    """
    _validate_inputs(wall_u_value, roof_u_value, wall_thermal_mass,
                     wall_solar_absorptance, roof_solar_absorptance)

    exterior_plaster = MaterialSpec(
        name="ExteriorPlaster",
        roughness="MediumRough",
        thickness=EXTERIOR_PLASTER_THICKNESS,
        conductivity=PLASTER_K,
        density=PLASTER_DENSITY,
        specific_heat=PLASTER_CP,
        solar_absorptance=wall_solar_absorptance,
        visible_absorptance=wall_solar_absorptance,
    )
    roof_screed = MaterialSpec(
        name="RoofScreed",
        roughness="MediumRough",
        thickness=ROOF_SCREED_THICKNESS,
        conductivity=PLASTER_K,
        density=PLASTER_DENSITY,
        specific_heat=PLASTER_CP,
        solar_absorptance=roof_solar_absorptance,
        visible_absorptance=roof_solar_absorptance,
    )

    # --- Wall: mass layer (exact mass) + insulation or solved conductivity
    wall_mass, wall_insulation, wall_mode = _mass_and_insulation(
        target_r_layers=1.0 / wall_u_value - FILM_R_WALL,
        r_plasters=exterior_plaster.r_value + INTERIOR_PLASTER.r_value,
        mass_thickness=wall_mass_thickness(wall_thermal_mass),
        mass_k_nominal=WALL_MASS_K_NOMINAL,
        mass_density=WALL_MASS_DENSITY,
        mass_cp=WALL_MASS_CP,
        mass_name="WallMassLayer",
        insulation_name="WallInsulation",
        what=f"wall U={wall_u_value:.3f} with mass {wall_thermal_mass:.1f} kJ/m2K",
        u_max=max_wall_u_value(wall_thermal_mass),
    )

    # --- Roof: fixed slab + insulation or solved conductivity
    roof_slab, roof_insulation, roof_mode = _mass_and_insulation(
        target_r_layers=1.0 / roof_u_value - FILM_R_ROOF,
        r_plasters=roof_screed.r_value + INTERIOR_PLASTER.r_value,
        mass_thickness=ROOF_SLAB_THICKNESS,
        mass_k_nominal=ROOF_SLAB_K_NOMINAL,
        mass_density=ROOF_SLAB_DENSITY,
        mass_cp=ROOF_SLAB_CP,
        mass_name="RoofSlab",
        insulation_name="RoofInsulation",
        what=f"roof U={roof_u_value:.3f}",
        u_max=max_roof_u_value(),
    )

    wall_layers = (exterior_plaster.name,
                   *((wall_insulation.name,) if wall_insulation else ()),
                   wall_mass.name, INTERIOR_PLASTER.name)
    roof_layers = (roof_screed.name,
                   *((roof_insulation.name,) if roof_insulation else ()),
                   roof_slab.name, INTERIOR_PLASTER.name)

    materials: tuple[MaterialSpec, ...] = (
        exterior_plaster,
        *((wall_insulation,) if wall_insulation else ()),
        wall_mass,
        INTERIOR_PLASTER,               # wall inside face and roof ceiling
        roof_screed,
        *((roof_insulation,) if roof_insulation else ()),
        roof_slab,
        STRUCTURAL_CONCRETE_DECK,
        ACOUSTIC_TILE,
        CARPET,
        INTERIOR_GYPSUM,
        INTERIOR_SOUND_INSULATION,
    )

    constructions: tuple[ConstructionSpec, ...] = (
        ConstructionSpec(name="ExteriorWall", layers=wall_layers),
        ConstructionSpec(
            name="InteriorWall",
            layers=(INTERIOR_GYPSUM.name, INTERIOR_SOUND_INSULATION.name,
                    INTERIOR_GYPSUM.name),
        ),
        ConstructionSpec(name="Roof", layers=roof_layers),
        ConstructionSpec(
            name="InteriorCeilingFloor",
            # outside (bottom of floor surface) -> inside (top, room floor)
            layers=(ACOUSTIC_TILE.name, STRUCTURAL_CONCRETE_DECK.name, CARPET.name),
        ),
        ConstructionSpec(
            name="InteriorCeilingFloorReversed",
            # the same slab from the room below: outside (carpet above) -> inside (tile)
            layers=(CARPET.name, STRUCTURAL_CONCRETE_DECK.name, ACOUSTIC_TILE.name),
        ),
    )

    return ConstructionSet(
        materials=materials,
        constructions=constructions,
        exterior_wall="ExteriorWall",
        interior_wall="InteriorWall",
        roof="Roof",
        interior_ceiling_floor="InteriorCeilingFloor",
        interior_ceiling="InteriorCeilingFloorReversed",
        ground_floor_ffactor=GROUND_FLOOR_FFACTOR,
        wall_build_mode=wall_mode,
        roof_build_mode=roof_mode,
    )


# ---------- Surface-to-construction mapping ----------

def get_construction_for_surface(
    surface_type: str,        # geometry.SurfaceType: Floor, Ceiling, Roof, Wall
    boundary_condition: str,  # geometry.BoundaryCondition
    construction_set: ConstructionSet,
) -> str:
    """
    Decide which construction to assign to a Surface, given its type
    and boundary condition. Centralizes the mapping so generator.py
    doesn't hard-code it.
    """
    st = surface_type
    bc = boundary_condition

    if st == "Wall" and bc == "Outdoors":
        return construction_set.exterior_wall
    if st == "Wall" and bc == "Surface":
        return construction_set.interior_wall
    if st == "Roof":
        return construction_set.roof
    if st == "Ceiling" and bc == "Surface":
        return construction_set.interior_ceiling
    if st == "Floor" and bc == "Surface":
        return construction_set.interior_ceiling_floor
    if st == "Floor" and bc in ("Ground", "GroundFCfactorMethod"):
        raise ValueError("ground floors use one F-factor construction per zone: "
                         "ground_floor_construction_name(zone_name)")

    raise ValueError(
        f"No construction defined for surface_type={st!r} with "
        f"boundary_condition={bc!r}"
    )


# ---------- Helpers ----------

def _validate_inputs(
    wall_u_value: float,
    roof_u_value: float,
    wall_thermal_mass: float,
    wall_solar_absorptance: float,
    roof_solar_absorptance: float,
) -> None:
    for name, u, film in (("wall_u_value", wall_u_value, FILM_R_WALL),
                          ("roof_u_value", roof_u_value, FILM_R_ROOF)):
        if u <= 0:
            raise ValueError(f"{name} must be positive, got {u}")
        if 1.0 / u <= film:
            raise ValueError(f"{name}={u} is above the film-only limit {1.0 / film:.2f}")
    if wall_thermal_mass <= 0:
        raise ValueError(f"wall_thermal_mass must be positive, got {wall_thermal_mass}")
    for name, a in (("wall_solar_absorptance", wall_solar_absorptance),
                    ("roof_solar_absorptance", roof_solar_absorptance)):
        if not (ABSORPTANCE_MIN <= a <= ABSORPTANCE_MAX):
            raise ValueError(f"{name} must be in [{ABSORPTANCE_MIN}, {ABSORPTANCE_MAX}], got {a}")


def _mass_and_insulation(
    *,
    target_r_layers: float,
    r_plasters: float,
    mass_thickness: float,
    mass_k_nominal: float,
    mass_density: float,
    mass_cp: float,
    mass_name: str,
    insulation_name: str,
    what: str,
    u_max: float,
) -> tuple[MaterialSpec, Optional[MaterialSpec], BuildMode]:
    """Mass layer of fixed thickness (exact heat capacity) plus either an
    insulation layer (nominal conductivity) or a solved conductivity."""
    r_insulation = target_r_layers - r_plasters - mass_thickness / mass_k_nominal

    if r_insulation >= MIN_INSULATION_R:
        mass = MaterialSpec(name=mass_name, roughness="MediumRough",
                            thickness=mass_thickness, conductivity=mass_k_nominal,
                            density=mass_density, specific_heat=mass_cp)
        insulation = MaterialSpec(name=insulation_name, roughness="MediumRough",
                                  thickness=r_insulation * INSULATION_K,
                                  conductivity=INSULATION_K,
                                  density=INSULATION_DENSITY, specific_heat=INSULATION_CP)
        return mass, insulation, "insulated"

    r_mass = target_r_layers - r_plasters
    k = mass_thickness / r_mass if r_mass > 0 else float("inf")
    if k > MASS_K_MAX:
        raise ValueError(
            f"Cannot build {what}: needs mass-layer conductivity {k:.2f} W/m.K "
            f"> {MASS_K_MAX} (largest feasible U {u_max:.3f} W/m2K)."
        )
    mass = MaterialSpec(name=mass_name, roughness="MediumRough",
                        thickness=mass_thickness, conductivity=k,
                        density=mass_density, specific_heat=mass_cp)
    return mass, None, "solved_conductivity"
