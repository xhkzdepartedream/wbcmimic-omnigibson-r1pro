"""Reject a moved cabinet if it introduces external overlap or loses contained items."""
import numpy as np
from .seed_scene import array
from .util import pose_to_mat_xyzw


def external_overlaps(cabinet):
    import omnigibson as og
    import omnigibson.lazy as lazy
    own={link.prim_path for link in cabinet.links.values()}
    hits=set()
    meshes=0
    for link in cabinet.links.values():
        for geom in link.collision_meshes.values():
            path=geom.prim_path
            def report(hit):
                body=str(hit.rigid_body)
                if body and body not in own: hits.add((link.prim_path,body))
                return True
            mesh_id=lazy.pxr.PhysicsSchemaTools.encodeSdfPath(path)
            if geom.prim.GetTypeName()=='Mesh':
                og.sim.physics_backend.overlap_mesh(*mesh_id,reportFn=report)
            else:
                og.sim.physics_backend.overlap_shape(*mesh_id,reportFn=report)
            meshes+=1
    if meshes==0: raise RuntimeError('No cabinet collision geometry was queried')
    return hits


def move_cabinet(adapter, translation, grippers):
    import omnigibson as og
    from omnigibson.object_states import Inside
    cabinet=adapter.cabinet
    old_p,old_q=cabinet.get_position_orientation()
    old=pose_to_mat_xyzw(array(old_p),array(old_q))
    old_joints=array(cabinet.get_joint_positions())
    before=external_overlaps(cabinet)
    contained=[]
    for obj in adapter.env.task.object_scopes[0].values():
        if obj is None or obj==cabinet or Inside not in obj.states: continue
        if obj.states[Inside].get_value(cabinet): contained.append(obj)
    new_p=array(old_p)+np.asarray(translation,dtype=float)
    cabinet.set_position_orientation(adapter.th.tensor(new_p,dtype=adapter.th.float32),old_q)
    og.sim.render()
    after=external_overlaps(cabinet)
    new_hits=after-before
    report=dict(translation=list(translation),source_object_world=old.tolist(),
                baseline_external_overlaps=sorted(before),moved_external_overlaps=sorted(after),
                new_external_overlaps=sorted(new_hits),initially_inside=[o.name for o in contained])
    if new_hits:
        report.update(valid=False,reason='NEW_EXTERNAL_OVERLAP')
        return report
    for _ in range(6):
        st=adapter.read()
        adapter.act(adapter.action(st,np.zeros(21),grippers))
    p,q=cabinet.get_position_orientation()
    new=pose_to_mat_xyzw(array(p),array(q))
    lost=[o.name for o in contained if not o.states[Inside].get_value(cabinet)]
    root_error=float(np.linalg.norm(array(p)-new_p))
    joint_change=float(np.max(np.abs(array(cabinet.get_joint_positions())-old_joints)))
    report.update(target_object_world=new.tolist(),lost_inside=lost,settled_root_error_m=root_error,
                  settled_joint_change=joint_change,valid=not lost and root_error<=.002 and joint_change<=.002)
    if not report['valid']:report['reason']='INITIAL_RELATION_OR_STATE_CHANGED'
    return report
