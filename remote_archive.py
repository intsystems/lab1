"""Bounded, seekable HTTP range reads for extracting one remote ZIP member."""
from __future__ import annotations

import io
from collections import OrderedDict
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class HTTPRangeFile(io.RawIOBase):
    """Fail on servers ignoring Range instead of downloading a whole archive."""

    def __init__(self, url, block_size=1024*1024, max_blocks=16):
        super().__init__()
        if block_size < 1 or max_blocks < 1:
            raise ValueError('Block size and cache capacity must be positive')
        self.url, self.block_size, self.max_blocks = url, block_size, max_blocks
        self.cache = OrderedDict()
        self.pos = 0
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount('https://', HTTPAdapter(max_retries=retry))
        try:
            with self.session.get(url, headers=self._headers(0, 0), stream=True, timeout=60) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise OSError('Server does not support bounded HTTP range requests')
                self.size = int(response.headers['Content-Range'].rsplit('/', 1)[1])
                if response.headers['Content-Range'] != f'bytes 0-0/{self.size}':
                    raise OSError('Incorrect archive size probe')
        except Exception:
            self.close()
            raise

    @staticmethod
    def _headers(start, end):
        return {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.pos+offset
        elif whence == io.SEEK_END:
            position = self.size+offset
        else:
            raise ValueError('Unknown seek origin')
        if position < 0:
            raise ValueError('Cannot seek before archive start')
        self.pos = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        remaining = max(0, self.size-self.pos)
        size = remaining if size < 0 else min(size, remaining)
        parts = []
        while size:
            block, within = divmod(self.pos, self.block_size)
            if block not in self.cache:
                start = block*self.block_size
                end = min(start+self.block_size, self.size)-1
                with self.session.get(self.url, headers=self._headers(start, end),
                                      stream=True, timeout=60) as response:
                    response.raise_for_status()
                    expected_range = f'bytes {start}-{end}/{self.size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected_range:
                        raise OSError('Incorrect HTTP range response')
                    data = response.content
                    if len(data) != end-start+1:
                        raise OSError('Truncated HTTP range')
                self.cache[block] = data
            self.cache.move_to_end(block)
            part = self.cache[block][within:within+size]
            parts.append(part)
            self.pos += len(part)
            size -= len(part)
            if len(self.cache) > self.max_blocks:
                self.cache.popitem(last=False)
        return b''.join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if hasattr(self, 'session'):
            self.session.close()
        super().close()
