"""MongoDB에 접속합니다. 주소는 환경 변수로만 받고 화면이나 응답에 출력하지 않습니다."""
import os

URI_VARIABLE = 'KSL_MONGODB_URI'
LOCAL_URI = 'mongodb://127.0.0.1:27017/'


def connect(uri=None, **options):
    """환경 변수의 주소(없으면 이 컴퓨터)로 접속합니다. 5초 안에 서버를 찾지 못하면 오류입니다."""
    from pymongo import MongoClient
    address = uri or os.environ.get(URI_VARIABLE, LOCAL_URI)
    return MongoClient(address, serverSelectionTimeoutMS=5000, **options)
