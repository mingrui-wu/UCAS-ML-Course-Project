import numpy as np
import pytest

from spatial_pipeline.config import AssociationConfig, FuserConfig, PoseConfig
from spatial_pipeline.contracts import Frame, FrameDepth, FramePose, ObjectObservation
from spatial_pipeline.modules.association import associate_objects
from spatial_pipeline.modules.fuser import align_geometry, locate_objects
from spatial_pipeline.modules.pose import _convert_da3_output, estimate_pose


def test_da3_conversion_restores_source_grid_intrinsics_and_c2w():
    """DA3 geometry is converted without changing its pixel-origin convention."""
    model_depth = np.fromfunction(lambda y, x: 1 + 10 * y + x, (4, 6), dtype=float)
    model_intrinsics = np.array(
        [[100.0, 1.0, 30.0], [2.0, 200.0, 40.0], [0.0, 0.0, 1.0]],
    )
    w2c = np.array(
        [[0.0, -1.0, 0.0, 3.0], [1.0, 0.0, 0.0, 4.0], [0.0, 0.0, 1.0, 5.0]],
    )

    depth, intrinsics, c2w = _convert_da3_output(
        model_depth, model_intrinsics, w2c, source_shape=(2, 3),
    )

    np.testing.assert_array_equal(
        depth, np.array([[1.0, 3.0, 5.0], [21.0, 23.0, 25.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        intrinsics,
        [[50.0, 0.5, 15.0], [1.0, 100.0, 20.0], [0.0, 0.0, 1.0]],
    )
    np.testing.assert_allclose(
        c2w,
        [[0.0, 1.0, 0.0, -4.0], [-1.0, 0.0, 0.0, 3.0],
         [0.0, 0.0, 1.0, -5.0], [0.0, 0.0, 0.0, 1.0]],
    )


def test_da3_conversion_marks_invalid_depth_without_mutating_input():
    model_depth = np.ones((4, 4), dtype=np.float64)
    model_depth[0, 3] = 0.0
    model_depth[3, 0] = -2.0
    model_depth[3, 3] = np.inf
    original = model_depth.copy()

    depth, _, _ = _convert_da3_output(
        model_depth, np.eye(3), np.column_stack((np.eye(3), np.zeros(3))),
        source_shape=(4, 4),
    )

    assert depth.dtype == np.float32
    assert depth[1, 1] == 1.0
    assert np.isnan(depth[0, 3])
    assert np.isnan(depth[3, 0])
    assert np.isnan(depth[3, 3])
    np.testing.assert_array_equal(model_depth, original)


def test_da3_upsampling_preserves_rays_and_does_not_extend_border():
    model_depth = np.fromfunction(lambda y, x: 1 + 10 * y + x, (4, 6), dtype=float)
    model_k = np.array([[4., 0, 2.], [0, 5., 1.], [0, 0, 1.]])
    depth, source_k, _ = _convert_da3_output(
        model_depth, model_k, np.column_stack((np.eye(3), np.zeros(3))), (8, 18),
    )

    assert depth.shape == (8, 18)
    assert depth[1, 3] == 7.0  # model pixel (x=1, y=0.5)
    np.testing.assert_allclose(
        np.linalg.solve(source_k, [3., 1., 1.]),
        np.linalg.solve(model_k, [1., .5, 1.]),
    )
    assert np.isnan(depth[-1, :]).all()
    assert np.isnan(depth[:, -1]).all()


@pytest.mark.parametrize("method", ["", "unknown_pose"])
def test_unknown_pose_method_fails_even_for_empty_input(tmp_path, method):
    with pytest.raises(ValueError, match="Unsupported pose method"):
        estimate_pose([], tmp_path / "pose", PoseConfig(method, None, "cpu", 504))

    assert not (tmp_path / "pose").exists()


@pytest.mark.parametrize("method", ["da3_nested", "lingbot_map"])
def test_known_pose_method_accepts_empty_input_without_model_or_output(tmp_path, method):
    config = PoseConfig(method, None, "cpu", 504, num_scale_frames=None)

    assert estimate_pose([], tmp_path / "pose", config) == []
    assert not (tmp_path / "pose").exists()


def test_da3_requires_existing_local_checkpoint_before_reading_frames(tmp_path):
    pose_dir = tmp_path / "pose"
    config = PoseConfig("da3_nested", tmp_path / "missing", "cpu", 504)

    with pytest.raises(FileNotFoundError, match="DA3"):
        estimate_pose([Frame(0, 0.0, tmp_path / "missing.png")], pose_dir, config)

    assert not pose_dir.exists()


@pytest.mark.parametrize("num_scale_frames", [None, 0, -1])
def test_lingbot_requires_positive_scale_frame_count_for_nonempty_input(
    tmp_path, num_scale_frames,
):
    config = PoseConfig("lingbot_map", None, "cpu", 518, num_scale_frames)

    with pytest.raises(ValueError, match="num_scale_frames"):
        estimate_pose([Frame(0, 0.0, tmp_path / "missing.png")], tmp_path / "pose", config)


def test_direct_geometry_pairs_by_frame_id_and_preserves_depth_pose_and_k(tmp_path):
    depth_20 = tmp_path / "depth_20.npy"
    depth_0 = tmp_path / "depth_0.npy"
    np.save(depth_20, np.full((2, 2), 2.0, dtype=np.float32))
    np.save(depth_0, np.full((2, 2), 3.0, dtype=np.float32))
    k_20 = ((20.0, 0.0, 1.0), (0.0, 21.0, 1.0), (0.0, 0.0, 1.0))
    k_0 = ((10.0, 0.0, 1.0), (0.0, 11.0, 1.0), (0.0, 0.0, 1.0))
    transform_0 = ((1.0, 0.0, 0.0, 4.0), (0.0, 1.0, 0.0, 5.0),
                   (0.0, 0.0, 1.0, 6.0), (0.0, 0.0, 0.0, 1.0))
    transform_20 = ((1.0, 0.0, 0.0, 7.0), (0.0, 1.0, 0.0, 8.0),
                    (0.0, 0.0, 1.0, 9.0), (0.0, 0.0, 0.0, 1.0))
    depths = [FrameDepth(20, depth_20, k_20), FrameDepth(0, depth_0, k_0)]
    poses = [
        FramePose(0, transform_0, tmp_path / "not_read_0.npy", ((1.0,),)),
        FramePose(20, transform_20, tmp_path / "not_read_20.npy", ((1.0,),)),
    ]

    geometries = align_geometry(depths, poses, FuserConfig("direct", {}))

    assert [item.frame_id for item in geometries] == [20, 0]
    assert [item.depth_path for item in geometries] == [depth_20, depth_0]
    assert [item.intrinsics for item in geometries] == [k_20, k_0]
    assert geometries[0].T_world_from_camera == transform_20
    assert geometries[1].T_world_from_camera == transform_0


def test_direct_geometry_rejects_mismatched_frame_ids_without_reading_reference(tmp_path):
    depth_path = tmp_path / "depth.npy"
    np.save(depth_path, np.ones((1, 1), dtype=np.float32))
    depth = FrameDepth(0, depth_path, ((1.0, 0.0, 0.0),) * 3)
    pose = FramePose(
        1, ((1.0, 0.0, 0.0, 0.0),) * 3 + ((0.0, 0.0, 0.0, 1.0),),
        tmp_path / "not_read.npy", ((1.0,),),
    )

    with pytest.raises(ValueError, match="same frame IDs"):
        align_geometry([depth], [pose], FuserConfig("direct", {}))


@pytest.mark.parametrize("duplicate_in", ["depth", "pose"])
def test_direct_geometry_rejects_duplicate_frame_ids(tmp_path, duplicate_in):
    depth_path = tmp_path / "depth.npy"
    np.save(depth_path, np.ones((1, 1), dtype=np.float32))
    k = ((1.0, 0.0, 0.0),) * 3
    c2w = ((1.0, 0.0, 0.0, 0.0),) * 3 + ((0.0, 0.0, 0.0, 1.0),)
    depths = [FrameDepth(0, depth_path, k)]
    poses = [FramePose(0, c2w, tmp_path / "not_read.npy", ((1.0,),))]
    if duplicate_in == "depth":
        depths.append(FrameDepth(0, depth_path, k))
    else:
        poses.append(FramePose(0, c2w, tmp_path / "not_read_2.npy", ((1.0,),)))

    with pytest.raises(ValueError, match="frame IDs.*unique"):
        align_geometry(depths, poses, FuserConfig("direct", {}))


def test_direct_geometry_projects_and_groups_known_object_positions(tmp_path):
    depth_paths = [tmp_path / "depth_0.npy", tmp_path / "depth_1.npy"]
    mask_paths = [tmp_path / "mask_0.npy", tmp_path / "mask_1.npy"]
    for path in depth_paths:
        np.save(path, np.array([[2.0, np.nan], [np.nan, np.nan]], dtype=np.float32))
    for path in mask_paths:
        np.save(path, np.array([[True, False], [False, False]], dtype=bool))
    k = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    c2w = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
           (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    geometries = align_geometry(
        [FrameDepth(index, path, k) for index, path in enumerate(depth_paths)],
        [FramePose(index, c2w, tmp_path / f"not_read_{index}.npy", ((1.0,),))
         for index in range(2)],
        FuserConfig("direct", {}),
    )
    observations = [
        ObjectObservation("obs_0", 0, "red bag", (0.0, 0.0, 1.0, 1.0), mask_paths[0]),
        ObjectObservation("obs_1", 1, "red bag", (0.0, 0.0, 1.0, 1.0), mask_paths[1]),
    ]

    located = locate_objects(observations, geometries)
    records = associate_objects(located, AssociationConfig("centroid_dbscan", {"eps": 0.01}))

    assert [item.position_world for item in located] == [(0.0, 0.0, 2.0)] * 2
    assert [(item.object_id, item.observation_ids) for item in records] == [
        ("object_000001", ["obs_0", "obs_1"]),
    ]
