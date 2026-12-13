"""Registry of transport mechanisms."""
from .base import Mechanism, Param, Check
from .tunnelling import Coherent, TrapAssisted, GlazmanMatveev, BandToBand
from .emission import Schottky, PooleFrenkel
from .hopping import NNHopping, VRH, Polaron, GDM
from .sclc import SCLCTrap, SCLCExp
from .other import OhmicMetallic
from .multiphonon import MultiphononTAT, VoltageDivision, ParallelLayers, ln_henry_lang
from .molecular import SingleLevel

ALL = [Coherent(), TrapAssisted(), GlazmanMatveev(), BandToBand(), Schottky(), PooleFrenkel(),
       NNHopping(), VRH(), Polaron(), GDM(), SCLCTrap(), SCLCExp(), OhmicMetallic()]
REGISTRY = {m.key: m for m in ALL}
# opt-in mechanisms: available by key (Bayesian comparison, GUI) but not in the
# default screen, because they are expensive or need extra context (a gate stack)
EXTRA = [MultiphononTAT(), SingleLevel()]
REGISTRY.update({m.key: m for m in EXTRA})


SHORT = {
    "coherent": "Coherent tunnelling (direct/FN)", "tat": "Trap-assisted tunnelling",
    "glazman_matveev": "Glazman–Matveev chains", "band_to_band": "Band-to-band (Zener) tunnelling",
    "schottky": "Schottky emission", "poole_frenkel": "Poole–Frenkel emission",
    "nn_hopping": "Nearest-neighbour / ionic hopping", "vrh": "Variable-range hopping",
    "polaron": "Polaron (Marcus) hopping", "gdm": "Gaussian-disorder hopping",
    "sclc_trap": "SCLC with a discrete trap level", "sclc_exp": "SCLC with exponential traps",
    "ohmic_metallic": "Metallic path (pinhole/filament)",
    "mp_tat": "Multiphonon trap-assisted tunnelling",
    "single_level": "Single-level resonant tunnelling (molecular)",
}


def short_name(key: str) -> str:
    return SHORT.get(key, key)


def get(key: str) -> Mechanism:
    return REGISTRY[key]


__all__ = ["Mechanism", "Param", "Check", "ALL", "EXTRA", "REGISTRY", "get", "SHORT", "short_name"]
