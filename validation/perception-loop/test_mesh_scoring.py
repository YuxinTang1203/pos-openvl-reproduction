"""Truth-frame tests prevent evaluator transforms from masquerading as model error."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

pxr = pytest.importorskip('pxr')
from pxr import Usd, UsdGeom, Gf

spec = importlib.util.spec_from_file_location('mesh_scoring', Path(__file__).with_name('score_mesh_correspondence.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_recorded_body_pose_replaces_authored_root_placement(tmp_path):
    path = tmp_path/'asset.usda'
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/Object')
    root.AddTranslateOp().Set(Gf.Vec3d(100, -50, 20))
    root.AddRotateXYZOp().Set(Gf.Vec3f(20, 40, 10))
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, '/Object/visual')
    mesh.GetPointsAttr().Set([(0,0,0),(.01,0,0),(0,.02,0)])
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0,1,2])
    mesh.GetSubdivisionSchemeAttr().Set('none')
    mesh.AddTranslateOp().Set(Gf.Vec3d(.1,.2,.3))
    invisible = UsdGeom.Xform.Define(stage, '/Object/collision')
    invisible.GetVisibilityAttr().Set('invisible')
    collision = UsdGeom.Mesh.Define(stage, '/Object/collision/mesh')
    collision.GetPointsAttr().Set([(50,50,50),(51,50,50),(50,51,50)])
    collision.GetFaceVertexCountsAttr().Set([3])
    collision.GetFaceVertexIndicesAttr().Set([0,1,2])
    collision.GetSubdivisionSchemeAttr().Set('none')
    stage.GetRootLayer().Save()
    loaded, provenance = module.load_mesh(path)
    np.testing.assert_allclose(loaded.vertices, [[.1,.2,.3],[.11,.2,.3],[.1,.22,.3]],atol=1e-8)
    assert len(provenance['prims']) == 1


def test_missed_and_wrong_measurements_remain_in_coverage_denominator():
    rows = [dict(eligible=True,accepted=False,error_mm=None,error_px=None),
            dict(eligible=True,accepted=True,error_mm=20.,error_px=10.),
            dict(eligible=True,accepted=True,error_mm=1.,error_px=.5)]
    result = module.summarize(rows)
    assert result['eligible'] == 3 and result['correct_5mm'] == 1
