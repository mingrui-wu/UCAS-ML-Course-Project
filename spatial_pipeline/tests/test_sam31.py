import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from spatial_pipeline.contracts import Frame, FrameGeometry, FrameSet


class MultiplexResponses:
    """A small replay at the official predictor request boundary."""

    def __init__(self):
        self.first = np.zeros((8, 8), dtype=bool)
        self.first[1:4, 2:5] = True
        self.second = np.zeros((8, 8), dtype=bool)
        self.second[5:7, 6:8] = True
        self.requests = []
        self.concept = None

    def handle_request(self, request):
        self.requests.append(request)
        match request["type"]:
            case "start_session":
                return {"session_id": "demo"}
            case "add_prompt":
                self.concept = request["text"]
                return {"frame_index": 0, "outputs": self.outputs([], [])}
            case "reset_session":
                self.concept = None
                return {"is_success": True}
            case "close_session":
                return {"is_success": True}
            case other:
                raise AssertionError(other)

    def handle_stream_request(self, request):
        for index in range(3):
            if self.concept == "person":
                ids, masks = ([4], [self.first]) if index != 1 else ([], [])
            elif self.concept == "boat":
                ids, masks = ([4], [self.second]) if index != 0 else ([], [])
            else:
                ids, masks = ([8], [self.first]) if index != 1 else ([], [])
            yield {"frame_index": index, "outputs": self.outputs(ids, masks)}

    @staticmethod
    def outputs(ids, masks):
        return {
            "out_obj_ids": np.asarray(ids, dtype=np.int64),
            "out_binary_masks": np.asarray(masks, dtype=bool).reshape(-1, 8, 8),
            "out_boxes_xywh": np.tile([0.25, 0.125, 0.375, 0.375], (len(ids), 1)),
            "out_probs": np.full(len(ids), 0.95),
        }


class Sam31Tests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        images = self.root / "tracking_frames"
        images.mkdir()
        frames = []
        for index, (frame_id, timestamp) in enumerate(((0, 0.12), (4, 0.31), (8, 0.48))):
            image = images / f"{index:06d}.jpg"
            Image.new("RGB", (8, 8)).save(image)
            frames.append(Frame(frame_id, timestamp, image))
        self.frames = FrameSet(self.root / "clip.mp4", frames, [0, 4, 8])

    def test_base_session_api_omits_unsupported_state_offload_for_multiplex(self):
        from spatial_pipeline.modules.sam31 import _allow_default_state_offload_argument

        class MultiplexModel:
            def init_state(self, *, resource_path, offload_video_to_cpu=False, async_loading_frames=False):
                return resource_path, offload_video_to_cpu, async_loading_frames

        model = MultiplexModel()
        _allow_default_state_offload_argument(model)
        self.assertEqual(model.init_state(
            resource_path="frames", offload_video_to_cpu=True,
            offload_state_to_cpu=False, async_loading_frames=True,
        ), ("frames", True, True))
        with self.assertRaises(ValueError):
            model.init_state(resource_path="frames", offload_state_to_cpu=True)

    def test_one_session_resets_between_concepts_and_namespaces_native_ids(self):
        from spatial_pipeline.modules.sam31 import track_concepts

        adapter = MultiplexResponses()
        result = track_concepts(adapter, self.frames, ("person", "boat"), self.root / "masks")
        self.assertEqual([t.native_id for t in result.tracks], [4, 4])
        self.assertEqual(len({t.object_id for t in result.tracks}), 2)
        self.assertEqual([r["type"] for r in adapter.requests],
                         ["start_session", "add_prompt", "reset_session", "add_prompt", "close_session"])
        self.assertEqual([r["frame_index"] for r in adapter.requests if r["type"] == "add_prompt"], [0, 0])

    def test_sparse_tracking_preserves_original_indices_and_timestamps(self):
        from spatial_pipeline.modules.sam31 import track_concepts, write_tracking_metadata

        adapter = MultiplexResponses()
        result = track_concepts(adapter, self.frames, ("person",), self.root / "masks")
        path = write_tracking_metadata(self.root, self.frames, result)
        payload = json.loads(path.read_text())
        self.assertEqual([(f["frame_id"], f["timestamp_s"]) for f in payload["frames"]],
                         [(0, 0.12), (4, 0.31), (8, 0.48)])
        observations = payload["tracks"][0]["observations"]
        self.assertEqual([(o["tracking_index"], o["frame_id"], o["timestamp_s"]) for o in observations],
                         [(0, 0, 0.12), (2, 8, 0.48)])
        self.assertEqual(observations[0]["box_xyxy"], [2, 1, 5, 4])
        with Image.open(self.root / observations[0]["mask_path"]) as mask:
            np.testing.assert_array_equal(np.asarray(mask).astype(bool), adapter.first)

    def test_repeated_cross_concept_mask_overlap_removes_duplicate_track(self):
        from spatial_pipeline.modules.sam31 import track_concepts

        replay = MultiplexResponses()
        result = track_concepts(replay, self.frames, ("person", "boat", "pedestrian"), self.root / "masks")
        self.assertEqual([t.concept for t in result.tracks], ["person", "boat"])
        self.assertEqual(len(result.duplicates), 1)
        self.assertEqual(result.duplicates[0]["kept_object_id"], result.tracks[0].object_id)

    def test_cross_concept_deduplication_retains_unique_frame_coverage(self):
        from spatial_pipeline.modules.sam31 import track_concepts

        class LongerDuplicate(MultiplexResponses):
            def handle_stream_request(self, request):
                for response in super().handle_stream_request(request):
                    if self.concept == "pedestrian" and response["frame_index"] == 1:
                        response["outputs"] = self.outputs([8], [self.first])
                    yield response

        result = track_concepts(LongerDuplicate(), self.frames, ("person", "pedestrian"), self.root / "masks")
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(list(result.tracks[0].observations), [0, 4, 8])

    def test_geometry_metadata_and_viewer_share_track_masks(self):
        from spatial_pipeline.config import load_config
        from spatial_pipeline.export import export_object_metadata
        from spatial_pipeline.modules.fuser import locate_objects
        from spatial_pipeline.modules.sam31 import geometry_observations, track_concepts
        from view_results import mask_png

        result = track_concepts(MultiplexResponses(), self.frames, ("person",), self.root / "masks")
        geoframes = FrameSet(self.frames.video_path, self.frames.frames[::2], [0, 8])
        geometry = []
        for frame in geoframes.frames:
            depth_path = self.root / f"depth_{frame.frame_id}.npy"
            np.save(depth_path, np.full((8, 8), 2, dtype=np.float32))
            geometry.append(FrameGeometry(frame.frame_id, depth_path, np.eye(3).tolist(), np.eye(4).tolist()))
        observations, objects = geometry_observations(result.tracks, geoframes, {result.tracks[0].object_id: "A person in a dark coat."})
        observations = locate_objects(observations, geometry)

        config = load_config("configs/object_rgb_sam31.yaml")
        config.output_dir = self.root
        path = export_object_metadata(config, geoframes, geometry, {0: ["person"], 8: []}, observations, objects)
        metadata = json.loads(path.read_text())
        track = metadata["objects"][0]
        self.assertEqual(track["semantic_concept"], "person")
        self.assertEqual(track["appearance_description"], "A person in a dark coat.")
        self.assertEqual(track["observation_ids"], [o["observation_id"] for o in metadata["observations"]])
        self.assertEqual(metadata["observations"][1]["timestamp_s"], 0.48)
        self.assertEqual(metadata["observations"][0]["position_world"], [6.0, 4.0, 2.0])
        png = mask_png(self.root, metadata["observations"][0], metadata["frames"][0])
        self.assertTrue(png.startswith(b"\x89PNG"))

    def test_debug_overlay_matches_sample_pts_and_preserves_rgb_assets(self):
        import av

        from scripts.run_sam31_demo import write_overlay
        from spatial_pipeline.modules.sam31 import track_concepts

        replay = MultiplexResponses()
        result = track_concepts(replay, self.frames, ("person",), self.root / "masks")
        before = [frame.image_path.read_bytes() for frame in self.frames.frames]
        overlay = write_overlay(self.root, self.frames, result)
        with av.open(overlay) as movie:
            times = [frame.time for frame in movie.decode(video=0)]
        np.testing.assert_allclose(times, [0.0, 0.19, 0.36], atol=0.002)
        self.assertEqual([frame.image_path.read_bytes() for frame in self.frames.frames], before)

    def test_video_sampler_uses_the_same_pts_for_tracking_and_geometry(self):
        import av

        from spatial_pipeline.modules.dataloader import extract_keyframes, extract_tracking_frames

        clip = self.root / "tiny.mp4"
        with av.open(str(clip), "w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.width = stream.height = 8
            stream.pix_fmt = "yuv420p"
            for _ in range(7):
                frame = av.VideoFrame.from_ndarray(np.zeros((8, 8, 3), np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        geoframes = extract_keyframes(clip, self.root / "geometry_frames", 4)
        trackframes = extract_tracking_frames(clip, self.root / "sam_frames", 2)
        self.assertEqual([f.frame_id for f in trackframes.frames], [0, 2, 4, 6])
        self.assertEqual([f.image_path.name for f in trackframes.frames],
                         ["000000.jpg", "000001.jpg", "000002.jpg", "000003.jpg"])
        self.assertEqual([(f.frame_id, f.timestamp_s) for f in geoframes.frames], [(0, 0.0), (4, 0.4)])
        self.assertEqual(geoframes.frames[1].timestamp_s, trackframes.frames[2].timestamp_s)


if __name__ == "__main__":
    unittest.main()
