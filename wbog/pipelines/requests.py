"""三条流程的请求对象：纯配置数据，不含任何活体仿真句柄。

每个请求都只承载已解析的配置、输出目录与运行区间；工厂、任务组件和记录器由调用方
按请求内容装配。本模块不读文件、不创建环境，也不解释任务专有字段。``components``
是必填字段，由 CLI 侧的注册器显式注入，流程内部不按任务名查表。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from wbog.config.seed_manifest import SeedManifest
from wbog.contracts.task_configuration import TaskManifestView
from wbog.contracts.task_hooks import InitializationRequest, TaskComponents


@dataclass(frozen=True)
class SourceReplayRequest:
    """一次源示范回放请求。

    属性:
      · seed: 已解析种子清单，提供 episode、数据与视频路径。
      · task: 已解析任务清单视图，提供角色与资产描述。
      · segment: 回放区间 ``(start_frame, end_frame)``，end 不含。
      · output_directory: 本次运行的输出目录。
      · environment_config: 交给会话工厂的完整环境配置。
      · video_config: 可选的相机与抽帧配置；None 时由调用方使用默认。
      · components: 已装配的任务组件，由 CLI 注册器显式注入。

    本类型只描述请求，不负责加载示范数据或创建环境。
    """

    seed: SeedManifest
    task: TaskManifestView
    segment: tuple[int, int]
    output_directory: str
    environment_config: Mapping[str, object]
    components: TaskComponents
    video_config: Mapping[str, object] | None = None
    #: 从第几个动作之后开始保存场景快照；旧入口默认 4400。
    snapshot_start: int = 4400
    #: 是否为进度帧写出 PNG；旧入口默认写出。
    save_frames: bool = True


@dataclass(frozen=True)
class GenerationRequest:
    """一次目标增广生成请求。

    属性:
      · seed: 已解析种子清单。
      · task: 已解析任务清单视图。
      · source_run_directory: 已完成的源回放产物目录。
      · segment: 生成区间 ``(start_frame, end_frame)``，end 不含。
      · initialization_request: 本次运行的初态改动请求；不改共享任务清单。
      · output_directory: 本次运行的输出目录。
      · environment_config: 交给会话工厂的完整环境配置。
      · components: 已装配的任务组件，由 CLI 注册器显式注入。
      · waypoint_config: 可选的路点与求解器参数。
      · video_config: 可选的相机与抽帧配置。

    生成请求不含质量判定配置；质量判定是下游离线步骤。
    """

    seed: SeedManifest
    task: TaskManifestView
    source_run_directory: str
    segment: tuple[int, int]
    initialization_request: InitializationRequest
    output_directory: str
    environment_config: Mapping[str, object]
    components: TaskComponents
    waypoint_config: Mapping[str, object] | None = None
    video_config: Mapping[str, object] | None = None
    #: 是否为进度帧写出 PNG；旧入口默认写出。
    save_frames: bool = True


@dataclass(frozen=True)
class ActionReplayRequest:
    """一次独立动作回放请求。
    属性:
      · seed: 已解析种子清单，与生成运行的 run_context 一致。
      · task: 已解析任务清单视图，与生成运行的 run_context 一致。
      · generation_directory: 已完成生成运行的产物目录。
      · output_directory: 本次回放的输出目录。
      · environment_config: 交给会话工厂的完整环境配置。
      · components: 已装配的任务组件，由 CLI 注册器显式注入。
      · video_config: 可选的相机与抽帧配置。

    回放请求只引用生成产物与初始快照，不携带任何源示范或求解器配置。
    """

    seed: SeedManifest
    task: TaskManifestView
    generation_directory: str
    output_directory: str
    environment_config: Mapping[str, object]
    components: TaskComponents
    video_config: Mapping[str, object] | None = None
    #: 每多少控制步保存一张真实图像；1 表示逐控制步，30 表示 1 fps。
    frame_stride: int = 1
    video_width: int = 1024
    video_height: int = 768


@dataclass(frozen=True)
class RunResult:
    """一次流程的对外结果。

    属性:
      · status: ``COMPLETED``／``FAILED``／``PARTIAL``；中途失败但已落盘部分产物时
        记 ``PARTIAL``。旧 CLI 认的 ``PASS`` 等状态由薄壳在写摘要时保持。
      · run_directory: 本次运行的输出目录。
      · executed_actions: 实际执行并记录的动作数。
      · error: 失败原因；成功时为 None。
      · artifact_paths: 产物名到路径的映射，路径由流程写入时登记。

    本类型不含任何"通过／未通过质量判据"的字段。
    """

    status: str
    run_directory: str
    executed_actions: int
    error: str | None = None
    artifact_paths: Mapping[str, str] = field(default_factory=dict)
