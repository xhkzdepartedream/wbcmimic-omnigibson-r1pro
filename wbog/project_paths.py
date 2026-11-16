"""项目根目录相对路径的唯一来源。

以前硬编码的路径（``Path('/home/binjie/yyl/wbcmimic_og')``、已废弃的 ``hf_*`` 别名、
``root / 'runs'``）现在都经由本模块解析。根目录由本文件所在位置推导，因此整个项目
可以整体搬移而不必改动任何调用点。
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

# 已下载的 LeRobot episode 分片（保留自 HuggingFace 镜像下载时的目录结构）。
EP543_DATA = EP543 / "data" / "chunk-002" / "file-009.parquet"
EP577_DATA = EP577 / "data" / "chunk-002" / "file-011.parquet"
EP543_ZED_RGB = (
    EP543 / "videos" / "observation.rgb.zed_link_camera_0" / "chunk-002" / "file-026.mp4"
)
EP577_ZED_RGB = (
    EP577 / "videos" / "observation.rgb.zed_link_camera_0" / "chunk-002" / "file-032.mp4"
)
META_EPISODES = META / "meta" / "episodes"

# 源 episode 543 在 zed 视频中的起始偏移；用于首帧对比图。
SOURCE_EPISODE_START_S = 1909.5

# 保留的结果。新实验仍然写入 RUNS；一次运行在通过验收与筛选之后才被提升进
# RETAINED。参见 outputs/retained/organization.json。
RETAINED = OUTPUTS / "retained"

RUN_SOURCE_REPLAY = RETAINED / "ep543" / "source"
RUN_GENERATE_IDENTITY = RETAINED / "ep543" / "identity" / "generation"
RUN_GENERATE_XMINUS5CM = RETAINED / "ep543" / "xminus5cm" / "generation"
RUN_REPLAY_30FPS = RETAINED / "ep543" / "xminus5cm" / "replay"
RUN_EP577_SOURCE = RETAINED / "ep577" / "source"

CHECK_MODEL = RETAINED / "checks" / "robot_model"
CHECK_WHOLEBODY = RETAINED / "checks" / "wholebody_control"
