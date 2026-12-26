"""영상 저장: 제한, 검사 실패, 저장 뒤 바뀐 파일, HTTP 응답."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from support import needs
from ksl.jobs.errors import ApiError
from ksl.uploads.store import UploadLimits, VideoStore

VIDEO = b'\0\0\0\x18ftypmp42' + b'\0' * 100
INFO = {'frames': 30, 'width': 640, 'height': 480, 'fps': 30.0}


class StoreCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.probed = []
        self.store = VideoStore(Path(folder.name) / 'data', UploadLimits(max_file_bytes=200), self.probe)

    def probe(self, path, limits):
        self.probed.append(path)
        return INFO

    def refused(self, code, status, content=VIDEO, name='a.mp4'):
        with self.assertRaises(ApiError) as caught:
            self.store.store(io.BytesIO(content), name)
        self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
        self.assert_nothing_left()

    def assert_nothing_left(self):
        self.assertEqual([*self.store.files.iterdir(), *self.store.scratch.iterdir()], [])


class SaveVideo(StoreCase):
    def test_saved_video_can_be_read_with_its_id(self):
        record = self.store.store(io.BytesIO(VIDEO), 'C:\\영상\\A.MP4')
        saved, path = self.store.get(record['file_id'])
        self.assertEqual((saved, path.read_bytes()), (record, VIDEO))
        self.assertEqual((record['bytes'], record['video_info'], record['status']), (len(VIDEO), INFO, 'stored'))
        self.assertEqual(list(self.store.scratch.iterdir()), [])

    def test_wrong_files_are_refused_before_decoding(self):
        self.refused('UNSUPPORTED_FILE_EXTENSION', 415, name='a.mov')
        self.refused('UNSUPPORTED_FILE_EXTENSION', 415, name=None)
        self.refused('EMPTY_VIDEO', 422, content=b'')
        self.refused('FILE_TOO_LARGE', 413, content=VIDEO + b'\0' * 200)
        self.refused('INVALID_VIDEO', 422, content=b'not a video file')
        self.assertEqual(self.probed, [])

    def test_failed_probe_leaves_no_file_and_frees_the_slot(self):
        def failed(path, limits):
            raise ApiError(422, 'VIDEO_LIMIT_EXCEEDED', '제한')
        self.store.probe = failed
        for _ in range(3):
            self.refused('VIDEO_LIMIT_EXCEEDED', 422)

    def test_failed_registration_removes_the_file(self):
        def failed(record):
            raise OSError
        self.store._register = failed
        with self.assertRaises(OSError):
            self.store.store(io.BytesIO(VIDEO), 'a.mp4')
        self.assert_nothing_left()

    def test_only_two_uploads_at_once(self):
        for _ in range(2):
            self.store.slots.acquire()
        self.refused('UPLOAD_BUSY', 429)

    def test_changed_or_missing_file_is_reported(self):
        record = self.store.store(io.BytesIO(VIDEO), 'a.mp4')
        path = self.store.get(record['file_id'])[1]
        for change in (lambda: path.write_bytes(VIDEO[:-1] + b'\1'), path.unlink):
            change()
            with self.assertRaises(ApiError) as caught:
                self.store.get(record['file_id'])
            self.assertEqual((caught.exception.status, caught.exception.code), (409, 'STORED_FILE_CHANGED'))

    def test_unknown_id(self):
        for file_id in ('none', '../registry', '0' * 36):
            with self.subTest(file_id=file_id), self.assertRaises(ApiError) as caught:
                self.store.get(file_id)
            self.assertEqual(caught.exception.status, 404)


@needs('fastapi', 'httpx', 'multipart')
class UploadApi(StoreCase):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from ksl.serving.upload_api import create_app
        self.client = TestClient(create_app(self.store), raise_server_exceptions=False)

    def send(self, **files):
        return self.client.post('/v1/videos', files=files)

    def test_upload_and_read_back(self):
        answer = self.send(video=('a.mp4', VIDEO))
        self.assertEqual(answer.status_code, 201)
        file_id = answer.json()['file_id']
        self.assertEqual(self.client.get(f'/v1/videos/{file_id}').json()['sha256'], answer.json()['sha256'])
        self.assertEqual(self.client.get(f'/v1/videos/{file_id}/content').content, VIDEO)

    def test_store_errors_become_http_answers(self):
        answer = self.send(video=('a.txt', VIDEO))
        self.assertEqual((answer.status_code, answer.json()['detail']['code']), (415, 'UNSUPPORTED_FILE_EXTENSION'))
        self.assertEqual(self.client.get('/v1/videos/none').status_code, 404)

    def test_form_must_have_exactly_one_video(self):
        for files in ({'other': ('a.mp4', VIDEO)}, {'video': ('a.mp4', VIDEO), 'more': ('b.mp4', VIDEO)}):
            with self.subTest(files=list(files)):
                self.assertGreaterEqual(self.send(**files).status_code, 400)
        self.assert_nothing_left()


@needs('cv2')
class ProbeRealVideo(unittest.TestCase):
    """OpenCV로 만든 실제 영상을 끝까지 읽어 봅니다."""

    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / 'video.mp4'
        writer = cv2.VideoWriter(str(cls.path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
        for number in range(12):
            writer.write(np.full((48, 64, 3), number * 20, dtype=np.uint8))
        writer.release()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def answer(self, path=None, seconds=10, side=100, frames=100):
        from ksl.uploads.probe import probe_answer
        return probe_answer(path or self.path, seconds, side, frames)

    def test_information_comes_from_decoded_frames(self):
        code, answer = self.answer()
        info = answer['video_info']
        self.assertEqual((code, info['frames'], info['width'], info['height'], info['fps']), (0, 12, 64, 48, 10))

    def test_each_limit(self):
        for limits in ({'seconds': 1}, {'side': 50}, {'frames': 11}):
            with self.subTest(limits=limits):
                code, answer = self.answer(**limits)
                self.assertEqual((code, answer['code']), (2, 'VIDEO_LIMIT_EXCEEDED'))

    def test_fewer_frames_than_the_file_says(self):
        with mock.patch('ksl.uploads.probe.read_frames', return_value=[]):
            self.assertEqual(self.answer()[1]['code'], 'INVALID_VIDEO')

    def test_broken_file(self):
        broken = self.path.with_name('broken.mp4')
        broken.write_bytes(VIDEO)
        self.assertEqual(self.answer(broken)[1]['code'], 'INVALID_VIDEO')


if __name__ == '__main__':
    unittest.main()
