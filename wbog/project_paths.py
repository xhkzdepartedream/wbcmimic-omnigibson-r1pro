"""Single source of project-root-relative paths.

Everything that used to be hard-coded (``Path('/home/binjie/yyl/wbcmimic_og')``,
the retired ``hf_*`` aliases, ``root / 'runs'``) resolves through this module.
The root is located from this file's position, so the project can be moved
without touching call sites.
"""
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

DATA = PROJECT / "data" / "behavior"
EP543 = DATA / "ep543"
EP577 = DATA / "ep577"
META = DATA / "meta"

OUTPUTS = PROJECT / "outputs"
RUNS = OUTPUTS / "runs"
CHECKS = OUTPUTS / "checks"
MAINTENANCE = OUTPUTS / "maintenance"

CONFIGS = PROJECT / "configs"
TESTS = PROJECT / "tests"
DOCS = PROJECT / "docs"

BEHAVIOR = Path("/home/binjie/BEHAVIOR-1K")

# Downloaded LeRobot episode shards (structure preserved from the HF mirror download).
EP543_DATA = EP543 / "data" / "chunk-002" / "file-009.parquet"
EP577_DATA = EP577 / "data" / "chunk-002" / "file-011.parquet"
EP543_ZED_RGB = (
    EP543 / "videos" / "observation.rgb.zed_link_camera_0" / "chunk-002" / "file-026.mp4"
)
EP577_ZED_RGB = (
    EP577 / "videos" / "observation.rgb.zed_link_camera_0" / "chunk-002" / "file-032.mp4"
)
META_EPISODES = META / "meta" / "episodes"

# Source episode 543 starts at this offset of the zed video; used for the first-frame panel.
SOURCE_EPISODE_START_S = 1909.5

# Retained results. New experiments still write to RUNS; a run is promoted into
# RETAINED after acceptance and selection. See outputs/retained/organization.json.
RETAINED = OUTPUTS / "retained"

RUN_SOURCE_REPLAY = RETAINED / "ep543" / "source"
RUN_GENERATE_IDENTITY = RETAINED / "ep543" / "identity" / "generation"
RUN_GENERATE_XMINUS5CM = RETAINED / "ep543" / "xminus5cm" / "generation"
RUN_REPLAY_30FPS = RETAINED / "ep543" / "xminus5cm" / "replay"
RUN_EP577_SOURCE = RETAINED / "ep577" / "source"

CHECK_MODEL = RETAINED / "checks" / "robot_model"
CHECK_WHOLEBODY = RETAINED / "checks" / "wholebody_control"
