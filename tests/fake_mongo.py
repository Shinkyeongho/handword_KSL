"""MongoDB 서버 없이 저장 규칙을 시험하기 위한 메모리 저장소입니다.

이 저장소의 코드가 쓰는 연산만 흉내 냅니다. KSL_TEST_MONGODB_URI를 지정하면 같은 시험을
실제 MongoDB로 실행하므로, 흉내 낸 동작이 진짜와 같은지도 확인할 수 있습니다.
"""
import copy
from contextlib import contextmanager
import os
import re
from types import SimpleNamespace
import uuid


def _value(document, path):
    for name in path.split('.'):
        if not isinstance(document, dict) or name not in document:
            return None
        document = document[name]
    return document


def _matches(document, query):
    for path, wanted in query.items():
        value = _value(document, path)
        if not isinstance(wanted, dict):
            if value != wanted:
                return False
            continue
        checks = {'$in': lambda given: value in given, '$gte': lambda given: value is not None and value >= given,
                  '$regex': lambda given: isinstance(value, str) and re.search(given, value)}
        if not all(checks[name](given) for name, given in wanted.items()):
            return False
    return True


def _assign(document, path, value):
    *parents, last = path.split('.')
    for name in parents:
        document = document.setdefault(name, {})
    document[last] = copy.deepcopy(value)


class Rows(list):
    def limit(self, count):
        return Rows(self[:count])


class Collection:
    def __init__(self):
        self.documents = {}
        self.unique = set()

    def create_index(self, keys, unique=False, name=None):
        if unique:
            self.unique.add(keys)

    def _save(self, document):
        from pymongo.errors import DuplicateKeyError
        for path in self.unique:
            if any(other['_id'] != document['_id'] and _value(other, path) == _value(document, path)
                   for other in self.documents.values()):
                raise DuplicateKeyError(path)
        self.documents[document['_id']] = copy.deepcopy(document)

    def insert_one(self, document):
        from pymongo.errors import DuplicateKeyError
        if document['_id'] in self.documents:
            raise DuplicateKeyError('_id')
        self._save(document)

    def find(self, query=None, fields=None):
        return Rows(copy.deepcopy(row) for row in self.documents.values() if _matches(row, query or {}))

    def find_one(self, query, fields=None):
        return next(iter(self.find(query)), None)

    def count_documents(self, query):
        return len(self.find(query))

    def _change(self, document, changes, inserting=False):
        for path, value in changes.get('$set', {}).items():
            _assign(document, path, value)
        for path, value in changes.get('$inc', {}).items():
            _assign(document, path, (_value(document, path) or 0) + value)
        for path, value in changes.get('$max', {}).items():
            old = _value(document, path)
            _assign(document, path, value if old is None else max(old, value))
        if inserting:
            for path, value in changes.get('$setOnInsert', {}).items():
                _assign(document, path, value)
        self._save(document)
        return document

    def update_one(self, query, changes, upsert=False):
        found = self.find_one(query)
        if found:
            self._change(found, changes)
        elif upsert:
            self._change({'_id': query['_id']}, changes, inserting=True)
        return SimpleNamespace(matched_count=int(bool(found)))

    def update_many(self, query, changes):
        for row in self.find(query):
            self._change(row, changes)

    def find_one_and_update(self, query, changes, return_document=None):
        found = self.find_one(query)
        return copy.deepcopy(self._change(found, changes)) if found else None

    def replace_one(self, query, document, upsert=False):
        self._save(document)


class Database(dict):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def __missing__(self, name):
        self[name] = Collection()
        return self[name]


class Client(dict):
    def __init__(self):
        super().__init__()
        self.closed = False
        self.admin = SimpleNamespace(command=lambda name: {'ok': 1})

    def __missing__(self, name):
        self[name] = Database(name)
        return self[name]

    def close(self):
        self.closed = True


@contextmanager
def opened_client():
    """(클라이언트, 시험용 DB 이름)입니다. 실제 서버를 쓰면 끝난 뒤 이번에 만든 DB만 지웁니다."""
    name, uri = f'ksl_demo_test_{uuid.uuid4().hex[:12]}', os.environ.get('KSL_TEST_MONGODB_URI')
    if not uri:
        yield Client(), name
        return
    from pymongo import MongoClient
    with MongoClient(uri, serverSelectionTimeoutMS=5000, tz_aware=True) as owner:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000, tz_aware=True)
        try:
            yield client, name
        finally:
            client.close()
            owner.drop_database(name)
