import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
import review_ny125_news as news

class NewsReviewTests(unittest.TestCase):
    def test_new_york_release_converts_to_utc_after_dst(self):
        result=news.build_snapshot(date(2026,11,6),'08:30',None,datetime(2026,11,6,12,tzinfo=timezone.utc))
        self.assertIn('event=CPI|2026-11-06T13:30:00Z',result)
        self.assertNotIn('event=NFP',result)
        self.assertIn('reviewed=CPI,NFP',result)

    def test_review_cannot_cover_remote_date_or_ambiguous_time(self):
        now=datetime(2026,11,6,12,tzinfo=timezone.utc)
        with self.assertRaises(ValueError):news.build_snapshot(date(2026,11,9),None,None,now)
        with self.assertRaises(ValueError):news.build_snapshot(date(2026,11,6),'25:00',None,now)
        with self.assertRaises(ValueError):news.build_snapshot(date(2026,11,1),'01:30',None,datetime(2026,11,1,12,tzinfo=timezone.utc))

    def test_cli_requires_explicit_cpi_nfp_and_review_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'news.txt'
            command=[sys.executable,str(Path(news.__file__)),'--date','2026-11-06','--no-cpi','--no-nfp','--output',str(out)]
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(out.exists())

if __name__=='__main__':unittest.main()
