"""KSL 원본 ZIP에서 고른 분류의 영상만 꺼내고, 번호와 라벨의 연결을 표로 남깁니다."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import PurePosixPath
import pickletools
import re
import shutil
from zipfile import ZipFile
from zlib import crc32

from ..common.files import HASH_BLOCK_BYTES, write_json, write_rows

MAX_LABEL_BYTES = 1_000_000
ALLOWED_OPERATIONS = {'MARK', 'DICT', 'PUT', 'INT', 'STRING', 'SETITEM', 'STOP'}


def read_labels(path):
    """pickle 라벨 파일을 실행하지 않고 명령 목록만 해석해 {번호: 이름}을 만듭니다."""
    raw = path.read_bytes()
    if len(raw) > MAX_LABEL_BYTES:
        raise ValueError('라벨 파일이 예상보다 큽니다.')
    operations = list(pickletools.genops(raw))
    if not operations or operations[-1][0].name != 'STOP':
        raise ValueError('불완전한 라벨 파일입니다.')
    if [operation.name for operation, _, _ in operations[:2]] != ['MARK', 'DICT']:
        raise ValueError('이 실습에서 지원하지 않는 라벨 형식입니다.')
    labels, pending = {}, []
    for operation, value, _ in operations:
        if operation.name not in ALLOWED_OPERATIONS:
            raise ValueError(f'지원하지 않는 pickle 명령입니다: {operation.name}')
        if operation.name in ('INT', 'STRING'):
            pending.append(value)
        elif operation.name == 'SETITEM':
            _add_label(labels, pending)
            pending = []
    if pending:
        raise ValueError('라벨 쌍이 완성되지 않았습니다.')
    return labels, hashlib.sha256(raw).hexdigest()


def _add_label(labels, pair):
    if len(pair) != 2 or type(pair[0]) is not int or not isinstance(pair[1], str):
        raise ValueError('정수 번호와 문자열 라벨의 연결 형식이 아닙니다.')
    number, label = pair
    if number in labels:
        raise ValueError('중복된 클래스 번호입니다.')
    labels[number] = label.strip()


@dataclass(frozen=True)
class Selection:
    """꺼낼 분류와 분류마다의 최대 개수입니다. 0이면 모두 꺼냅니다."""
    classes: list
    max_per_class: int = 0

    def takes(self, class_id, exported):
        return class_id in self.classes and (not self.max_per_class or exported[class_id] < self.max_per_class)


def _archive_entry(info, labels):
    """`분류/앞번호_분류.mp4` 경로를 검사하고 (항목, 분류 번호, 앞번호)를 돌려줍니다."""
    member = PurePosixPath(info.filename)
    if len(member.parts) != 2 or not re.fullmatch(r'\d{2}', member.parts[0]):
        raise ValueError(f'예상과 다른 경로: {info.filename}')
    match = re.fullmatch(r'(\d{2})_(\d{2})\.mp4', member.name, re.IGNORECASE)
    if not match or int(match[2]) != int(member.parts[0]):
        raise ValueError(f'폴더와 영상 클래스 번호를 확인하세요: {info.filename}')
    class_id = int(member.parts[0])
    if not labels.get(class_id):
        raise ValueError(f'라벨이 없는 영상 클래스: {class_id}')
    return info, class_id, match[1]


def _file_crc(path):
    checksum = 0
    with path.open('rb') as existing:
        for block in iter(lambda: existing.read(HASH_BLOCK_BYTES), b''):
            checksum = crc32(block, checksum)
    return checksum & 0xFFFFFFFF


def _export(archive, info, target):
    """영상을 새 파일로만 꺼냅니다. 이미 있으면 덮어쓰지 않고 내용이 같은지 확인합니다."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != info.file_size or _file_crc(target) != info.CRC:
            raise ValueError(f'기존 파일이 원본과 다릅니다. 덮어쓰지 않았습니다: {target}')
        return
    # 항목을 끝까지 읽으면 ZIP의 CRC도 함께 확인됩니다.
    with archive.open(info) as source, target.open('xb') as destination:
        shutil.copyfileobj(source, destination)


def _manifest_row(info, class_id, prefix, label, relative):
    return {
        'archive_member': info.filename, 'class_id': class_id, 'source_label': label, 'filename_prefix': prefix,
        'group_candidate': f'source_prefix_{prefix}', 'group_semantics_verified': False,
        'selected': bool(relative), 'local_relative_path': relative,
        'uncompressed_bytes': info.file_size, 'zip_crc32': f'{info.CRC:08x}', 'split': 'unassigned',
    }


def export_subset(zip_path, labels, label_hash, selection, root):
    """영상, 전체 목록, 라벨, 요약을 root에 저장하고 요약을 돌려줍니다."""
    with ZipFile(zip_path) as archive:
        videos = [info for info in archive.infolist() if info.filename.lower().endswith('.mp4')]
        entries = [_archive_entry(info, labels) for info in videos]
        counts = Counter(class_id for _, class_id, _ in entries)
        rows, exported = [], Counter()
        for info, class_id, prefix in sorted(entries, key=lambda item: item[0].filename):
            relative = ''
            if selection.takes(class_id, exported):
                relative = f'videos/{class_id:02d}/{PurePosixPath(info.filename).name}'
                _export(archive, info, root / relative)
                exported[class_id] += 1
            rows.append(_manifest_row(info, class_id, prefix, labels[class_id], relative))
    absent = [class_id for class_id in selection.classes if not counts[class_id]]
    if absent:
        raise ValueError(f'선택했지만 영상이 없는 클래스: {absent}')
    root.mkdir(parents=True, exist_ok=True)
    write_rows(root / 'manifest.csv', rows)
    write_json(root / 'class_labels.json', labels, allow_nan=True)
    report = {
        'source_zip': str(zip_path.resolve()), 'source_labels_sha256': label_hash,
        'class_count_with_videos': len(counts), 'video_count': len(videos),
        'nonempty_label_count': sum(bool(label) for label in labels.values()),
        'label_ids_without_videos': [number for number, label in labels.items() if label and not counts[number]],
        'selected_classes': {str(number): {'label': labels[number], 'archive_videos': counts[number],
                                           'exported': exported[number]} for number in selection.classes},
        'group_note': 'Filename prefix is a candidate group only; signer identity must be verified before claiming '
                      'person-independent evaluation.',
        'verification_scope': 'ZIP structure and selected member CRC checked; decoding, sign meaning and use '
                              'permissions are not verified by this script.',
    }
    write_json(root / 'dataset_report.json', report, allow_nan=True)
    return report
