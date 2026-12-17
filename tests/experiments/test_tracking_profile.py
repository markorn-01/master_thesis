"""Profiling must preserve results and restore production function bindings."""

import unittest

from experiments.turbulence.profile_tracking import instrumentation, measured


class TrackingProfileTests(unittest.TestCase):
    def test_timer_preserves_return_value_arguments_and_exceptions(self):
        rows = []
        current = dict(index=7)
        value = object()
        wrapped = measured("test", lambda x, *, y: (x, y), rows, current)

        self.assertEqual(wrapped(value, y=3), (value, 3))
        self.assertEqual(rows[0]["event"], 7)
        self.assertGreaterEqual(rows[0]["seconds"], 0)

        def fail():
            raise ValueError("original failure")

        wrapped = measured("failed", fail, rows, current)
        with self.assertRaisesRegex(ValueError, "original failure"):
            wrapped()

        self.assertEqual(rows[-1]["stage"], "failed")

    def test_namespace_bindings_are_restored_even_on_failure(self):
        import experiments.turbulence.streaming_history as stream
        import experiments.astrolink.expanded_event_tracking as expanded
        import experiments.astrolink.event_tracking as events

        original = (
            stream.expanded_tracking,
            expanded._event_candidates,
            events.select_events,
        )
        with self.assertRaisesRegex(RuntimeError, "abort profile"):
            with instrumentation([], dict(index=0)):
                self.assertIsNot(stream.expanded_tracking, original[0])
                self.assertIsNot(expanded._event_candidates, original[1])
                self.assertIsNot(events.select_events, original[2])
                raise RuntimeError("abort profile")

        self.assertIs(stream.expanded_tracking, original[0])
        self.assertIs(expanded._event_candidates, original[1])
        self.assertIs(events.select_events, original[2])


if __name__ == "__main__":
    unittest.main()
