"""在 OmniGibson 的 PhysX 后端重建停止态场景的碰撞几何与视图。"""

from contextlib import contextmanager

from wbog.contracts.scene_entities import SceneBindingError


@contextmanager
def _override_instance_methods(instance, **methods):
    """在一个同步调用期间替换实例方法，退出时恢复原有属性与方法解析。

    输入:
      · instance: 可写实例。
      · methods: 本次调用替换的方法名与可调用对象。
    输出:
      · 返回作用域，进入后替换生效，退出后恢复此前的实例属性。
    失败行为:
      · 替换期间的异常正常传播；已经写入的替换会回滚。
    """
    missing = object()
    originals = [(name, vars(instance).get(name, missing)) for name in methods]
    try:
        for name, method in methods.items():
            setattr(instance, name, method)
        yield
    finally:
        for name, value in originals:
            if value is missing:
                if name in vars(instance):
                    delattr(instance, name)
            else:
                setattr(instance, name, value)


def play_with_rebuilt_physx_geometry(sim):
    """从停止态 USD 启动 PhysX 并刷新 OmniGibson 视图，保持零个物理推进步。

    算法与依据:
      · Isaac Sim 6.0.1 默认启动回调用两个正时长子步热启动，碰撞可在这两步改变关节与根位姿。
      · PhysX 的 force_load_physics_from_usd 与 start_simulation 能直接构建场景查询几何。
      · 强制重载会使部分 Isaac 刚体视图失效，重播后必须在 OG 的状态缓存读取前重绑。
    输入:
      · sim: 已停止且 USD 已写好的 OmniGibson 3.9.3 PhysX 会话。
    过程:
      · 临时关闭默认预热回调，保留 OG 的 play、渲染、句柄刷新与控制器恢复顺序。
      · 在刷新句柄前重建 PhysX 视图并重绑失效刚体视图。
    输出:
      · 返回正在播放且步数与仿真时间均为零的仿真会话，无返回值。
    失败行为:
      · 停止态不成立、真实 prim 消失、重建失败、或有物理推进时抛异常并恢复临时回调配置。
    """
    from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
    from omni.physx import get_physx_interface

    if not sim.is_stopped():
        raise SceneBindingError('PhysX geometry restart requires a stopped session')
    backend = sim.physics_backend
    native_play = backend.play
    refresh_handles = sim.update_handles
    warm_start = SimulationManager.get_default_callback_status()['warm_start']

    def rigid_links():
        """枚举已初始化场景中带 Isaac 刚体视图的 link。"""
        for scene in sim.scenes:
            for obj in scene.objects:
                if obj.initialized:
                    for link in obj.links.values():
                        if getattr(link, '_rigid_prim_view', None) is not None:
                            yield link

    def start_physx_without_stepping():
        """构建场景查询几何并启动时间轴，随后刷新 PhysX 视图；后端错误向上传播。"""
        SimulationManager.enable_default_callbacks(enable_warm_start=False)
        try:
            physx = get_physx_interface()
            physx.force_load_physics_from_usd()
            physx.start_simulation()
            native_play()
            sim._refresh_physics_sim_view()
            SimulationManager._message_bus.dispatch_event(SimulationEvent.SIMULATION_SETUP.value, payload={})
            # 渲染会触发旧 prim 的失效通知，先让已初始化的 link 绑定重建后的 PhysX 句柄。
            for link in rigid_links():
                view = link._rigid_prim_view
                if not view.is_physics_handle_valid():
                    view.initialize(backend.physics_sim_view)
            SimulationManager._warmup_needed = False
        finally:
            SimulationManager.enable_default_callbacks(enable_warm_start=warm_start)

    def rebind_invalid_rigid_views():
        """把失效刚体视图重新绑定到现存 prim；prim 缺失时抛出 SceneBindingError。"""
        for link in rigid_links():
            view = link._rigid_prim_view
            if view.is_valid():
                continue
            if not sim.stage.GetPrimAtPath(link.prim_path).IsValid():
                raise SceneBindingError(f'prim disappeared during PhysX restart: {link.prim_path}')
            with sim.editing_usd():
                view = backend.create_rigid_body_view(link.prim_path)
            link._rigid_prim_view = view
            view.initialize(backend.physics_sim_view)

    def rebind_and_refresh_handles():
        """先重绑失效刚体视图，再执行 OG 的视图与缓存刷新；异常原样传播。"""
        rebind_invalid_rigid_views()
        refresh_handles()

    with _override_instance_methods(backend, play=start_physx_without_stepping):
        with _override_instance_methods(sim, update_handles=rebind_and_refresh_handles):
            sim.play()
    rebind_invalid_rigid_views()
    if not sim.is_playing() or sim.current_time_step_index != 0 or backend.current_time != 0:
        raise SceneBindingError('PhysX geometry restart advanced simulation or did not resume')
