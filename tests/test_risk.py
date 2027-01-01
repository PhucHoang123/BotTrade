import unittest
from risk import session_key


class SessionTests(unittest.TestCase):
    def test_naive_boundary(self):
        self.assertEqual(session_key('2026-10-05T17:59:00'), '2026-10-05')
        self.assertEqual(session_key('2026-10-05T18:00:00'), '2026-10-06')

    def test_utc_boundary(self):
        self.assertEqual(session_key('2026-10-05T21:59:00Z'), '2026-10-05')
        self.assertEqual(session_key('2026-10-05T22:00:00Z'), '2026-10-06')

    def test_winter_and_year_rollover(self):
        self.assertEqual(session_key('2026-12-31T22:59:00Z'), '2026-12-31')
        self.assertEqual(session_key('2026-12-31T23:00:00Z'), '2027-01-01')
