"""Pilot parameters. Treat every value here as a starting point, not a finding."""
from dataclasses import dataclass, asdict

ACTIONS = ("N", "S", "E", "W", "FORAGE", "REST", "WAIT")
MOVES = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}

# Tile codes as seen by the pet (5x5 local view). Out-of-bounds reads as WALL.
FLOOR, WALL, SHELTER = 0, 1, 2
PATCH_A_STOCKED, PATCH_B_STOCKED = 3, 4
PATCH_A_EMPTY, PATCH_B_EMPTY = 5, 6


@dataclass(frozen=True)
class WorldConfig:
    width: int = 16
    height: int = 16
    view_radius: int = 2            # 5x5 neighbourhood
    interior_walls: int = 24
    min_landmark_distance: int = 6  # path distance between shelter/patches

    energy_max: int = 100
    fatigue_max: int = 100
    energy_start: int = 60
    fatigue_start: int = 20
    n_bins: int = 5                 # energy/fatigue are binned in the observation

    move_energy_cost: int = 1
    move_fatigue_cost: int = 1
    forage_gain: int = 15
    patch_capacity: int = 1         # forage units restored at each replenishment
    replenish_interval: int = 20
    replenish_jitter: int = 0       # +/- ticks; 0 for the first split

    rest_fatigue_relief: int = 5
    rest_energy_cost: int = 1
    rest_energy_cost_every: int = 4  # every N consecutive rest ticks

    # Design additions not in the brief (flagged so they can be argued with):
    basal_energy_every: int = 4          # lose 1 energy every N ticks regardless,
                                         # otherwise WAIT forever is free
    exhaustion_blocks_movement: bool = True  # at max fatigue, moves fail,
                                             # otherwise fatigue has no consequence

    horizon: int = 1000

    def to_dict(self):
        return asdict(self)
