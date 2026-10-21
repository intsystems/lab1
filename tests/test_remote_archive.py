"""Range transport must never fall back to downloading the complete archive."""
import io
import unittest
from unittest.mock import MagicMock, patch
from remote_archive import HTTPRangeFile


class RemoteArchiveTests(unittest.TestCase):
    def test_seeking_and_cache(self):
        content = b'abcdefghijklmnop'
        def response(url, headers, **kwargs):
            start, end = map(int, headers['Range'].removeprefix('bytes=').split('-'))
            result = MagicMock(status_code=206)
            result.headers = {'Content-Range': f'bytes {start}-{end}/{len(content)}'}
            result.content = content[start:end+1]
            result.__enter__.return_value = result
            return result
        session = MagicMock()
        session.get.side_effect = response
        with patch('remote_archive.requests.Session', return_value=session):
            with HTTPRangeFile('https://example.com/archive', block_size=4) as remote:
                self.assertEqual(remote.read(6), b'abcdef')
                calls = session.get.call_count
                remote.seek(1)
                self.assertEqual(remote.read(3), b'bcd')
                self.assertEqual(session.get.call_count, calls)
                remote.seek(-2, io.SEEK_END)
                self.assertEqual(remote.read(), b'op')
                self.assertEqual(remote.read(), b'')
                with self.assertRaises(ValueError):
                    remote.seek(-1)
            session.close.assert_called_once()

    def test_range_ignored_fails_before_reading_response_body(self):
        response = MagicMock(status_code=200)
        response.__enter__.return_value = response
        session = MagicMock()
        session.get.return_value = response
        with patch('remote_archive.requests.Session', return_value=session):
            with self.assertRaisesRegex(OSError, 'bounded HTTP range'):
                HTTPRangeFile('https://example.com/archive')
        session.close.assert_called_once()
