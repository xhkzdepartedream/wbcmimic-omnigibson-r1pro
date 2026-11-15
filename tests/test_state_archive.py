"""Numeric state archives must survive changing serialized state lengths."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from wbog.state_archive import save_states, state_at, state_count
from scripts.replay_trajectory import validate_replay_input


class StateArchiveTests(unittest.TestCase):
    def test_variable_lengths_roundtrip_without_pickle(self):
        values = [np.arange(n, dtype=float) for n in (5, 9, 5, 12)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'states.npz'
            save_states(path, values, frame=np.arange(10, 14))
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['state_offsets'], [0, 5, 14, 19, 31])
                np.testing.assert_array_equal(archive['frame'], np.arange(10, 14))
                for i, value in enumerate(values):
                    np.testing.assert_array_equal(state_at(archive, i), value)
                with self.assertRaises(IndexError):
                    state_at(archive, 4)

    def test_equal_lengths_keep_legacy_layout(self):
        values = [np.arange(5, dtype=float), np.ones(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'states.npz'
            save_states(path, values)
            with np.load(path, allow_pickle=False) as archive:
                self.assertNotIn('state_offsets', archive)
                self.assertEqual(archive['states'].shape, (2, 5))
                np.testing.assert_array_equal(state_at(archive, 0), values[0])


    def test_replay_preflight_counts_frames_in_both_archive_formats(self):
        original = {'actions': np.zeros((3, 23)), 'q': np.zeros((4, 18))}
        for lengths in ((5, 5, 5, 5), (5, 9, 5, 12)):
            with self.subTest(lengths=lengths), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'states.npz'
                save_states(path, [np.arange(n) for n in lengths])
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(state_count(archive), 4)
                    self.assertIs(validate_replay_input(original, archive), original['actions'])

    def test_replay_preflight_rejects_missing_scene_or_robot_state(self):
        original = {'actions': np.zeros((3, 23)), 'q': np.zeros((4, 18))}
        with self.assertRaisesRegex(ValueError, r'N\+1'):
            validate_replay_input(original, {'states': np.zeros((3, 5))})
        with self.assertRaisesRegex(ValueError, r'N\+1'):
            validate_replay_input({**original, 'q': np.zeros((3, 18))},
                                  {'states': np.zeros((4, 5))})


if __name__ == '__main__':
    unittest.main()
